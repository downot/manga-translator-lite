"""MTL unified service HTTP server (MTL-01 .. MTL-04).

Routes:
  Health & Editor Probes:
    - GET  /health
    - GET  /api/me
    - GET  /api/sfx-dict
    - GET  /api/editor/embed-addon.js

  Control plane (Bearer token auth):
    - POST /mcp                                   (Streamable HTTP JSON-RPC 2.0 MCP)

  Data plane (Bearer token auth):
    - POST   /api/tasks/upload                    (streaming octet-stream or multipart/form-data)
    - GET    /api/tasks                           (list managed single-book tasks)
    - GET    /api/tasks/<task_id>                 (task metadata + disk_bytes)
    - DELETE /api/tasks/<task_id>                 (delete managed workspace)
    - GET    /api/tasks/<task_id>/exports/<lang>.cbz  (streaming CBZ download + SHA-256)

  Embedded Editor surface (per-task ?t=<editor_token> auth, relative-path proxy safe):
    - GET  /editor                                (serves editor.html, injects embed-addon.js into <head> when embed=1)
    - GET  /api/data
    - GET  /api/translations?lang=<LANG>
    - GET  /api/story
    - GET  /api/render-report
    - GET  /api/layout?lang=<LANG>
    - GET  /api/image?name=<IMG>
    - GET  /api/thumb?name=<IMG>                  (uses server_common.build_thumbnail cache)
    - GET  /api/capabilities
    - GET  /api/config
    - GET  /api/collab/presence
    - GET  /api/collab/stream
    - POST /api/save
    - POST /api/story & POST /api/story/save
    - POST /api/layout/save
    - POST /api/page/delete
    - POST /api/image/inpaint-region
    - POST /api/image/inpaint-undo
    - POST /api/sfx-dict/save
    - POST /api/collab/action | /api/collab/cursor | /api/collab/chat
    - POST /api/editor/redo-page
    - POST /api/editor/reclean-page
    - POST /api/editor/restart-task
    - POST /api/editor/render
    - GET  /api/editor/job?id=<job_id>
"""
from __future__ import annotations

import asyncio
import http.server
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import server_common as sc
from mtl_service import SERVICE_VERSION
from mtl_service.jobs import JobManager, JobNotFoundError, PipelineBackend
from mtl_service.mcp import MCPDispatcher
from mtl_service.workspace import (
    InvalidCBZError,
    ManagedTaskStore,
    PayloadTooLargeError,
    STREAM_CHUNK_BYTES,
    TaskNotFoundError,
    is_safe_task_id,
    sanitize_filename,
)

_TASK_ITEM_RE = re.compile(r"^/api/tasks/([^/]+)$")
_TASK_EXPORT_RE = re.compile(r"^/api/tasks/([^/]+)/exports/([^/]+)\.cbz$")

_IMAGE_CONTENT_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EMBED_ADDON_PATH = Path(__file__).resolve().parent / "embed_addon.js"


def default_detect_device() -> str:
    """Best-effort device probe without eagerly importing torch unless already loaded."""
    import sys

    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return "auto"
    try:
        if torch_mod.cuda.is_available():
            return "cuda"
        mps = getattr(torch_mod.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "cpu"


def _parse_bearer_token(header_val: Optional[str]) -> Optional[str]:
    if not header_val:
        return None
    parts = header_val.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def _parse_content_type(header_val: str) -> Tuple[str, Dict[str, str]]:
    parts = [p.strip() for p in (header_val or "").split(";") if p.strip()]
    if not parts:
        return "", {}
    ctype = parts[0].lower()
    params: Dict[str, str] = {}
    for part in parts[1:]:
        if "=" in part:
            k, v = part.split("=", 1)
            v = v.strip()
            if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
                v = v[1:-1]
            params[k.strip().lower()] = v
    return ctype, params


def _extract_multipart_upload(
    rfile: Any,
    content_length: int,
    boundary: str,
    max_bytes: int,
) -> Tuple[Any, Optional[str], Optional[str]]:
    """Stream-parse a multipart/form-data upload into a temp file with O(1) RAM usage.

    Returns ``(file_obj, filename, title)`` where ``file_obj`` is seeked to 0.
    """
    if content_length > max_bytes:
        raise PayloadTooLargeError(f"Upload exceeds limit of {max_bytes} bytes")

    # Spill raw body to disk first in fixed chunks
    with tempfile.TemporaryFile() as raw_tmp:
        remaining = content_length
        while remaining > 0:
            chunk = rfile.read(min(STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                break
            raw_tmp.write(chunk)
            remaining -= len(chunk)
        raw_tmp.seek(0)

        delim_line = ("--" + boundary).encode("latin-1")
        end_delim_line = ("--" + boundary + "--").encode("latin-1")

        out_file: Optional[Any] = None
        filename: Optional[str] = None
        title: Optional[str] = None

        try:
            first = raw_tmp.readline()
            while first and not first.strip().startswith(delim_line):
                first = raw_tmp.readline()
            if not first or first.strip().startswith(end_delim_line):
                raise InvalidCBZError("Multipart form is empty")

            while True:
                # Read part headers line by line (small)
                disp_name: Optional[str] = None
                disp_filename: Optional[str] = None
                header_bytes = 0
                while True:
                    hline = raw_tmp.readline()
                    if not hline:
                        break
                    header_bytes += len(hline)
                    if header_bytes > 65536:
                        raise InvalidCBZError("Multipart part header too large")
                    if hline in (b"\r\n", b"\n"):
                        break
                    decoded = hline.decode("utf-8", errors="replace").strip()
                    if decoded.lower().startswith("content-disposition:"):
                        _, params = _parse_content_type(decoded.split(":", 1)[1])
                        disp_name = params.get("name")
                        disp_filename = params.get("filename")

                is_file_part = disp_name == "file" or (
                    disp_filename is not None and out_file is None
                )
                if is_file_part and out_file is None:
                    out_file = tempfile.SpooledTemporaryFile(max_size=4 * 1024 * 1024)
                    if disp_filename:
                        filename = disp_filename

                text_chunks = [] if disp_name == "title" else None
                prev_tail = b""
                reached_end = False

                # Stream lines until the next boundary line; strip trailing \r\n before boundary
                while True:
                    line = raw_tmp.readline(STREAM_CHUNK_BYTES)
                    if not line:
                        reached_end = True
                        break
                    stripped = line.rstrip(b"\r\n")
                    if stripped == delim_line or stripped == end_delim_line:
                        # Strip the CRLF that preceded the boundary
                        if prev_tail.endswith(b"\r\n"):
                            prev_tail = prev_tail[:-2]
                        elif prev_tail.endswith(b"\n"):
                            prev_tail = prev_tail[:-1]
                        if prev_tail:
                            if is_file_part and out_file is not None:
                                out_file.write(prev_tail)
                            elif text_chunks is not None and sum(len(x) for x in text_chunks) < 4096:
                                text_chunks.append(prev_tail)
                        reached_end = stripped == end_delim_line
                        break
                    if prev_tail:
                        if is_file_part and out_file is not None:
                            out_file.write(prev_tail)
                        elif text_chunks is not None and sum(len(x) for x in text_chunks) < 4096:
                            text_chunks.append(prev_tail)
                    prev_tail = line

                if text_chunks is not None:
                    title = b"".join(text_chunks).decode("utf-8", errors="replace").strip() or None

                if reached_end:
                    break

            if out_file is None:
                raise InvalidCBZError("Multipart form is missing 'file' field")
            out_file.seek(0)
            return out_file, filename, title
        except Exception:
            if out_file is not None:
                out_file.close()
            raise


class MTLServiceState:
    """Shared service state (usable by both MTLServiceServer and in-process tests)."""

    def __init__(
        self,
        store: ManagedTaskStore,
        *,
        auth_token: str,
        backend: Optional[PipelineBackend] = None,
        device_probe: Optional[Callable[[], str]] = None,
        editor_html_path: Optional[Path] = None,
    ) -> None:
        if not auth_token or not auth_token.strip():
            raise ValueError("auth_token must be non-empty")
        self.store = store
        self.auth_token = auth_token.strip()
        self.device_probe = device_probe or default_detect_device
        self.jobs = JobManager(store, backend=backend)
        self.mcp = MCPDispatcher(store, self.jobs, device_probe=self.device_probe)
        self.editor_html_path = editor_html_path or (_REPO_ROOT / "editor.html")
        self.save_lock = threading.RLock()

    def active_jobs_probe(self) -> int:
        return self.jobs.active_count()

    def close(self) -> None:
        self.jobs.shutdown()


class MTLServiceServer(http.server.ThreadingHTTPServer):
    """Threaded HTTP server carrying the managed workspace, job manager, and MCP dispatcher."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        store: ManagedTaskStore,
        *,
        auth_token: str,
        backend: Optional[PipelineBackend] = None,
        device_probe: Optional[Callable[[], str]] = None,
        editor_html_path: Optional[Path] = None,
    ) -> None:
        self.state = MTLServiceState(
            store,
            auth_token=auth_token,
            backend=backend,
            device_probe=device_probe,
            editor_html_path=editor_html_path,
        )
        self.store = self.state.store
        self.auth_token = self.state.auth_token
        self.jobs = self.state.jobs
        self.mcp = self.state.mcp
        self.device_probe = self.state.device_probe
        self.active_jobs_probe = self.state.active_jobs_probe
        self.editor_html_path = self.state.editor_html_path
        self.save_lock = self.state.save_lock
        super().__init__(server_address, MTLRequestHandler)

    def server_close(self) -> None:
        self.state.close()
        super().server_close()


class MTLRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    @property
    def svc(self) -> Any:
        return self.server

    def _get_save_lock(self) -> Any:
        lock = getattr(self.svc, "save_lock", None)
        if lock is None:
            lock = threading.RLock()
            setattr(self.svc, "save_lock", lock)
        return lock

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if data:
            self.wfile.write(data)

    def _send_json(
        self,
        status: int,
        payload: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", extra_headers)

    def _send_error_json(self, status: int, code: str, message: str) -> None:
        self._send_json(status, {"error": code, "message": message})

    def _read_body_bytes(self, max_bytes: int = 8 * 1024 * 1024) -> Optional[bytes]:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks: list[bytes] = []
            total = 0
            try:
                while True:
                    size_line = self.rfile.readline(65536)
                    if not size_line:
                        self._send_error_json(400, "invalid_request", "Truncated chunked body")
                        return None
                    size_str = size_line.split(b";", 1)[0].strip()
                    chunk_len = int(size_str, 16)
                    if chunk_len < 0:
                        raise ValueError("negative chunk size")
                    if chunk_len == 0:
                        # Consume trailing headers up to empty line
                        while True:
                            trailer = self.rfile.readline(65536)
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    total += chunk_len
                    if total > max_bytes:
                        self._send_error_json(413, "payload_too_large", "Request body too large")
                        return None
                    data = self.rfile.read(chunk_len)
                    if len(data) < chunk_len:
                        self._send_error_json(400, "invalid_request", "Truncated chunk data")
                        return None
                    chunks.append(data)
                    crlf = self.rfile.readline(65536)
                    if crlf not in (b"\r\n", b"\n"):
                        self._send_error_json(400, "invalid_request", "Invalid chunk terminator")
                        return None
            except ValueError:
                self._send_error_json(400, "invalid_request", "Invalid chunked encoding")
                return None
            return b"".join(chunks)

        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None:
            self._send_error_json(411, "length_required", "Content-Length header is required")
            return None
        try:
            length = int(raw_cl)
            if length < 0:
                raise ValueError
        except ValueError:
            self._send_error_json(400, "invalid_request", "Invalid Content-Length")
            return None
        if length > max_bytes:
            self._send_error_json(413, "payload_too_large", "Request body too large")
            return None
        return self.rfile.read(length) if length > 0 else b""

    def _require_bearer_auth(self) -> bool:
        token = _parse_bearer_token(self.headers.get("Authorization"))
        if token is None or not secrets.compare_digest(token, self.svc.auth_token):
            self._send_error_json(401, "unauthorized", "Missing or invalid Bearer token")
            return False
        return True

    def _resolve_editor_task(
        self, query: Dict[str, Any]
    ) -> Optional[Tuple[str, Path, Dict[str, Any]]]:
        token = self.headers.get("X-Editor-Token") or (query.get("t") or [None])[0]
        if not token:
            self._send_error_json(401, "unauthorized", "Missing editor task token")
            return None
        found = self.svc.store.find_task_by_editor_token(token)
        if found is None:
            self._send_error_json(404, "not_found", "Invalid editor token or task not found")
            return None
        return found

    # ------------------------------------------------------------------
    # HTTP verbs
    # ------------------------------------------------------------------

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/health":
            self._handle_health()
            return

        if path == "/api/me":
            # Keep editor.html login badge hidden in managed single-book mode
            self._send_json(200, {"authenticated": False})
            return

        if path == "/api/sfx-dict":
            custom_sfx = self.svc.store.data_dir / "sfx_dictionary.json"
            repo_sfx = _REPO_ROOT / "sfx_dictionary.json"
            src = custom_sfx if custom_sfx.is_file() else (repo_sfx if repo_sfx.is_file() else None)
            self._send_bytes(
                200,
                src.read_bytes() if src else b"{}",
                "application/json; charset=utf-8",
            )
            return

        if path == "/api/editor/embed-addon.js":
            if _EMBED_ADDON_PATH.is_file():
                self._send_bytes(
                    200,
                    _EMBED_ADDON_PATH.read_bytes(),
                    "application/javascript; charset=utf-8",
                )
            else:
                self._send_error_json(404, "not_found", "embed-addon.js missing")
            return

        # Embedded editor GET surface (per-task token auth)
        if path in (
            "/editor",
            "/api/data",
            "/api/translations",
            "/api/story",
            "/api/render-report",
            "/api/layout",
            "/api/image",
            "/api/thumb",
            "/api/capabilities",
            "/api/config",
            "/api/collab/presence",
            "/api/collab/stream",
            "/api/editor/job",
        ):
            self._handle_editor_get(path, query)
            return

        # Prevent editor.html startup probe (/api/tasks with ?t= or X-Editor-Token) from
        # switching into multi-task sidebar mode even when behind an auth-injecting proxy.
        if path == "/api/tasks" and (
            self.headers.get("X-Editor-Token") or "t" in query or "super" in query
        ):
            self._send_error_json(404, "not_found", "Multi-task list disabled in single-book editor")
            return

        # Data-plane routes require Bearer token
        if not self._require_bearer_auth():
            return

        if path == "/api/tasks":
            self._handle_list_tasks(query)
            return

        m_export = _TASK_EXPORT_RE.match(path)
        if m_export:
            task_id = urllib.parse.unquote(m_export.group(1))
            lang = urllib.parse.unquote(m_export.group(2))
            self._handle_download_export(task_id, lang)
            return

        m_item = _TASK_ITEM_RE.match(path)
        if m_item:
            task_id = urllib.parse.unquote(m_item.group(1))
            self._handle_get_task(task_id)
            return

        self._send_error_json(404, "not_found", f"Unknown route: {path}")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        # Embedded editor POST surface (per-task token auth)
        if path in (
            "/api/save",
            "/api/story",
            "/api/story/save",
            "/api/layout/save",
            "/api/page/delete",
            "/api/image/inpaint-region",
            "/api/image/inpaint-undo",
            "/api/sfx-dict/save",
            "/api/collab/action",
            "/api/collab/cursor",
            "/api/collab/chat",
            "/api/editor/redo-page",
            "/api/editor/reclean-page",
            "/api/editor/restart-task",
            "/api/editor/render",
        ):
            self._handle_editor_post(path, query)
            return

        # Control plane (/mcp) & data plane (/api/tasks/upload) require Bearer auth
        if not self._require_bearer_auth():
            return

        if path == "/mcp":
            self._handle_mcp()
            return

        if path == "/api/tasks/upload":
            self._handle_upload(query)
            return

        self._send_error_json(404, "not_found", f"Unknown route: {path}")

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if not self._require_bearer_auth():
            return

        m_item = _TASK_ITEM_RE.match(path)
        if m_item:
            task_id = urllib.parse.unquote(m_item.group(1))
            self._handle_delete_task(task_id)
            return

        self._send_error_json(404, "not_found", f"Unknown route: {path}")

    # ------------------------------------------------------------------
    # Health & MCP
    # ------------------------------------------------------------------

    def _handle_health(self) -> None:
        self._send_json(
            200,
            {
                "status": "ok",
                "service": "mtl-service",
                "version": SERVICE_VERSION,
                "device": self.svc.device_probe(),
                "task_count": self.svc.store.count_tasks(),
                "active_jobs": self.svc.active_jobs_probe(),
            },
        )

    def _handle_mcp(self) -> None:
        body = self._read_body_bytes(max_bytes=2 * 1024 * 1024)
        if body is None:
            return
        status, resp_obj = self.svc.mcp.handle_jsonrpc(body)
        if resp_obj is None:
            self._send_bytes(status, b"", "application/json; charset=utf-8")
            return
        self._send_json(status, resp_obj)

    # ------------------------------------------------------------------
    # Data plane handlers
    # ------------------------------------------------------------------

    def _handle_upload(self, query: Dict[str, Any]) -> None:
        raw_cl = self.headers.get("Content-Length")
        if raw_cl is None:
            self._send_error_json(411, "length_required", "Content-Length header is required")
            return
        try:
            content_length = int(raw_cl)
            if content_length < 0:
                raise ValueError
        except ValueError:
            self._send_error_json(400, "invalid_request", "Invalid Content-Length")
            return

        ctype, cparams = _parse_content_type(self.headers.get("Content-Type", ""))
        header_filename = self.headers.get("X-Filename")
        header_title = self.headers.get("X-Title")
        query_filename = (query.get("filename") or [None])[0]
        query_title = (query.get("title") or [None])[0]

        filename = urllib.parse.unquote(header_filename or query_filename or "comic.cbz")
        title = urllib.parse.unquote(header_title or query_title or "") or None

        try:
            if ctype == "multipart/form-data":
                boundary = cparams.get("boundary")
                if not boundary:
                    self._send_error_json(400, "invalid_request", "Missing multipart boundary")
                    return
                tmp_stream, mp_filename, mp_title = _extract_multipart_upload(
                    self.rfile,
                    content_length,
                    boundary,
                    self.svc.store.max_upload_bytes,
                )
                try:
                    meta = self.svc.store.create_task_from_stream(
                        tmp_stream,
                        filename=mp_filename or filename,
                        title=mp_title or title,
                    )
                finally:
                    tmp_stream.close()
            else:
                meta = self.svc.store.create_task_from_stream(
                    self.rfile,
                    filename=filename,
                    title=title,
                    content_length=content_length,
                )
        except PayloadTooLargeError as exc:
            self._send_error_json(413, "payload_too_large", str(exc))
            return
        except InvalidCBZError as exc:
            self._send_error_json(400, "invalid_cbz", str(exc))
            return
        except Exception as exc:
            self._send_error_json(500, "internal_error", f"Upload failed: {exc}")
            return

        self._send_json(
            201,
            {
                "task_id": meta["task_id"],
                "title": meta["title"],
                "original_filename": meta["original_filename"],
                "page_count": meta["page_count"],
                "source_bytes": meta["source_bytes"],
                "source_sha256": meta["source_sha256"],
                "editor_token": meta["editor_token"],
                "created_at": meta["created_at"],
            },
        )

    def _handle_list_tasks(self, query: Dict[str, Any]) -> None:
        try:
            limit = int((query.get("limit") or ["50"])[0])
            offset = int((query.get("offset") or ["0"])[0])
        except ValueError:
            self._send_error_json(400, "invalid_request", "Invalid limit or offset")
            return
        tasks, total = self.svc.store.list_tasks(limit=limit, offset=offset)
        self._send_json(200, {"tasks": tasks, "total": total})

    def _handle_get_task(self, task_id: str) -> None:
        try:
            meta = self.svc.store.get_task(task_id, include_disk_bytes=True)
        except TaskNotFoundError:
            self._send_error_json(404, "not_found", f"Task not found: {task_id}")
            return
        self._send_json(200, meta)

    def _handle_delete_task(self, task_id: str) -> None:
        try:
            freed = self.svc.store.delete_task(task_id)
        except TaskNotFoundError:
            self._send_error_json(404, "not_found", f"Task not found: {task_id}")
            return
        self._send_json(200, {"deleted": True, "task_id": task_id, "freed_bytes": freed})

    def _handle_download_export(self, task_id: str, lang: str) -> None:
        if not is_safe_task_id(task_id) or not sc.is_safe_lang(lang):
            self._send_error_json(400, "invalid_request", "Invalid task_id or lang")
            return
        try:
            info = self.svc.store.get_export_cbz(task_id, lang)
        except TaskNotFoundError:
            self._send_error_json(404, "not_found", f"Task not found: {task_id}")
            return
        except ValueError as exc:
            self._send_error_json(400, "invalid_request", str(exc))
            return

        if info is None:
            self._send_error_json(
                404,
                "export_not_found",
                f"No rendered CBZ found for task={task_id} lang={lang}",
            )
            return

        export_path, size, sha256 = info
        safe_dl_name = sanitize_filename(f"{task_id}_{lang}.cbz")
        self.send_response(200)
        self.send_header("Content-Type", "application/vnd.comicbook+zip")
        self.send_header("Content-Length", str(size))
        self.send_header("X-Content-SHA256", sha256)
        self.send_header("Content-Disposition", f'attachment; filename="{safe_dl_name}"')
        self.end_headers()

        with export_path.open("rb") as f:
            while True:
                chunk = f.read(STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                self.wfile.write(chunk)

    # ------------------------------------------------------------------
    # Embedded editor handlers (MTL-04)
    # ------------------------------------------------------------------

    def _find_editable_image(self, task_dir: Path, img_name: Optional[str]) -> Optional[Path]:
        if not img_name:
            self._send_error_json(400, "invalid_request", "Image name required")
            return None
        ext = os.path.splitext(img_name)[1].lower()
        if "/" in img_name or "\\" in img_name or ext not in {".png", ".jpg", ".jpeg", ".webp"}:
            self._send_error_json(403, "forbidden", "Invalid image name")
            return None
        for sub in ("clean", "clean_v2"):
            candidate = sc.confine(f"{sub}/{img_name}", task_dir)
            if candidate is not None and candidate.is_file():
                return candidate
        self._send_error_json(404, "not_found", "Image not found")
        return None

    def _handle_editor_get(self, path: str, query: Dict[str, Any]) -> None:
        resolved = self._resolve_editor_task(query)
        if resolved is None:
            return
        task_id, task_dir, _meta = resolved

        if path == "/editor":
            html_path = self.svc.editor_html_path
            if not html_path.is_file():
                self._send_error_json(404, "not_found", "editor.html not found")
                return
            html = html_path.read_text(encoding="utf-8")
            if (query.get("embed") or ["0"])[0] == "1":
                script_tag = '<script src="./api/editor/embed-addon.js"></script>\n'
                if "</head>" in html:
                    html = html.replace("</head>", script_tag + "</head>", 1)
                elif "</body>" in html:
                    html = html.replace("</body>", script_tag + "</body>", 1)
                else:
                    html = script_tag + html
            self._send_bytes(200, html.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/data":
            p = task_dir / "pages.json"
            if p.is_file():
                try:
                    doc = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(doc, dict) and isinstance(doc.get("pages"), list):
                        for page in doc["pages"]:
                            if not isinstance(page, dict):
                                continue
                            clean_rel = page.get("clean")
                            if isinstance(clean_rel, str) and clean_rel:
                                clean_p = sc.confine(clean_rel, task_dir)
                                if clean_p is not None and clean_p.is_file():
                                    page["_image_mtime"] = str(clean_p.stat().st_mtime_ns)
                    self._send_json(200, doc, {"Cache-Control": "no-store"})
                except Exception:
                    self._send_bytes(
                        200,
                        p.read_bytes(),
                        "application/json; charset=utf-8",
                        {"Cache-Control": "no-store"},
                    )
            else:
                self._send_json(
                    200,
                    {"version": 2, "task_name": task_id, "pages": []},
                    {"Cache-Control": "no-store"},
                )
            return

        if path == "/api/translations":
            lang = (query.get("lang") or [None])[0]
            if not lang or not sc.is_safe_lang(lang):
                self._send_error_json(400, "invalid_request", "Valid lang is required")
                return
            tp = task_dir / "translations" / f"{lang}.json"
            if tp.is_file():
                mtime = str(os.path.getmtime(tp))
                self._send_bytes(
                    200,
                    tp.read_bytes(),
                    "application/json; charset=utf-8",
                    {"X-Translation-Mtime": mtime, "Cache-Control": "no-store"},
                )
            else:
                self._send_bytes(
                    200,
                    b"{}",
                    "application/json; charset=utf-8",
                    {"X-Translation-Mtime": "0", "Cache-Control": "no-store"},
                )
            return

        if path == "/api/story":
            sp = task_dir / "story.txt"
            data = sp.read_bytes() if sp.is_file() else b""
            self._send_bytes(200, data, "text/plain; charset=utf-8", {"Cache-Control": "no-store"})
            return

        if path == "/api/render-report":
            rp = task_dir / "render_report.json"
            data = rp.read_bytes() if rp.is_file() else b"{}"
            self._send_bytes(
                200, data, "application/json; charset=utf-8", {"Cache-Control": "no-store"}
            )
            return

        if path == "/api/layout":
            lang = (query.get("lang") or [None])[0]
            if not lang or not sc.is_safe_lang(lang):
                self._send_error_json(400, "invalid_request", "Valid lang is required")
                return
            lp = task_dir / "translations" / f"{lang}.layout.json"
            data = lp.read_bytes() if lp.is_file() else b"{}"
            self._send_bytes(
                200, data, "application/json; charset=utf-8", {"Cache-Control": "no-store"}
            )
            return

        if path in ("/api/image", "/api/thumb"):
            img_name = (query.get("name") or [None])[0]
            if not img_name or "/" in img_name or "\\" in img_name:
                self._send_error_json(403, "forbidden", "Invalid image name")
                return
            ext = os.path.splitext(img_name)[1].lower()
            if ext not in _IMAGE_CONTENT_TYPES:
                self._send_error_json(403, "forbidden", "Unsupported image extension")
                return
            for sub in ("clean", "clean_v2", "raw"):
                candidate = sc.confine(f"{sub}/{img_name}", task_dir)
                if candidate is not None and candidate.is_file():
                    if path == "/api/thumb":
                        thumb = sc.build_thumbnail(candidate, task_dir / ".thumbs", box=320)
                        if thumb is not None and thumb.is_file():
                            self._send_bytes(
                                200, thumb.read_bytes(), "image/jpeg", {"Cache-Control": "no-store"}
                            )
                            return
                    self._send_bytes(
                        200,
                        candidate.read_bytes(),
                        _IMAGE_CONTENT_TYPES[ext],
                        {"Cache-Control": "no-store"},
                    )
                    return
            self._send_error_json(404, "not_found", "Image not found")
            return

        if path == "/api/capabilities":
            # mtl_service manages single-book pipeline actions via /api/editor/* and MCP,
            # not the legacy CLI /api/pipeline/run endpoint.
            self._send_json(200, {"pipeline": False, "embed": True})
            return

        if path == "/api/config":
            cfg_file = self.svc.store.data_dir / "config.toml"
            if cfg_file.is_file():
                self._send_bytes(
                    200,
                    sc.read_config_as_json(str(cfg_file)).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
            else:
                self._send_json(200, {})
            return

        if path == "/api/collab/presence":
            self._send_json(200, {"users": []})
            return

        if path == "/api/collab/stream":
            # 204 No Content tells browser EventSource to stop reconnecting cleanly
            # in single-user managed mode (avoids 3-second infinite reconnect loops).
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return

        if path == "/api/editor/job":
            job_id = (query.get("id") or [None])[0]
            if not job_id:
                self._send_error_json(400, "invalid_request", "Missing job id")
                return
            try:
                job = self.svc.jobs.get_job(job_id)
            except JobNotFoundError:
                self._send_error_json(404, "not_found", f"Job not found: {job_id}")
                return
            if job.get("task_id") != task_id:
                self._send_error_json(403, "forbidden", "Job does not belong to this task")
                return
            self._send_json(200, job)
            return

    def _handle_editor_post(self, path: str, query: Dict[str, Any]) -> None:
        resolved = self._resolve_editor_task(query)
        if resolved is None:
            return
        task_id, task_dir, _meta = resolved

        body = self._read_body_bytes(max_bytes=64 * 1024 * 1024)
        if body is None:
            return

        if path in ("/api/story", "/api/story/save"):
            with self._get_save_lock():
                (task_dir / "story.txt").write_bytes(body)
            self._send_json(200, {"status": "success", "saved": True})
            return

        if path in ("/api/collab/action", "/api/collab/cursor", "/api/collab/chat"):
            self._send_json(200, {"status": "ok"})
            return

        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except Exception:
            self._send_error_json(400, "invalid_json", "Request body must be valid JSON")
            return

        if path == "/api/sfx-dict/save":
            if not isinstance(payload, dict):
                self._send_error_json(400, "invalid_payload", "SFX dictionary must be a JSON object")
                return
            with self._get_save_lock():
                (self.svc.store.data_dir / "sfx_dictionary.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            self._send_json(200, {"status": "success"})
            return

        if path == "/api/save":
            lang = (query.get("lang") or [None])[0]
            try:
                with self._get_save_lock():
                    if lang:
                        if not sc.is_safe_lang(lang):
                            self._send_error_json(400, "invalid_request", "Invalid lang")
                            return
                        sc.validate_translations_payload(payload)
                        tp = task_dir / "translations" / f"{lang}.json"
                        tp.parent.mkdir(parents=True, exist_ok=True)
                        tmp_tp = tp.with_name(f".{tp.name}.tmp.{os.getpid()}")
                        tmp_tp.write_text(
                            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                        )
                        os.replace(tmp_tp, tp)
                        mtime = os.path.getmtime(tp)
                        self.svc.store.update_language_status(
                            task_id, lang, {"state": "ready_for_review"}
                        )
                        self._send_json(
                            200, {"status": "success", "saved": True, "lang": lang, "mtime": mtime}
                        )
                    else:
                        sc.validate_pages_payload(payload)
                        # Strip transient cache-buster fields injected by /api/data
                        for pg in payload.get("pages") or []:
                            if isinstance(pg, dict):
                                pg.pop("_image_mtime", None)
                        pp = task_dir / "pages.json"
                        tmp_pp = pp.with_name(f".{pp.name}.tmp.{os.getpid()}")
                        tmp_pp.write_text(
                            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                        )
                        os.replace(tmp_pp, pp)
                        self._send_json(200, {"status": "success", "saved": True, "mtime": 0})
            except sc.PayloadError as exc:
                self._send_error_json(400, "invalid_payload", str(exc))
            return

        if path == "/api/layout/save":
            lang = (query.get("lang") or [None])[0]
            if not lang or not sc.is_safe_lang(lang):
                self._send_error_json(400, "invalid_request", "Invalid language format")
                return
            if not isinstance(payload, dict):
                self._send_error_json(400, "invalid_payload", "Layout payload must be an object")
                return
            with self._get_save_lock():
                tp = task_dir / "translations"
                tp.mkdir(parents=True, exist_ok=True)
                lp = tp / f"{lang}.layout.json"
                tmp_lp = lp.with_name(f".{lp.name}.tmp.{os.getpid()}")
                tmp_lp.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                os.replace(tmp_lp, lp)
            self._send_json(200, {"status": "success"})
            return

        if path == "/api/page/delete":
            page_index = payload.get("page_index")
            clean_name = payload.get("clean")
            block_ids = set(payload.get("block_ids") or [])
            result: Dict[str, Any] = {
                "status": "success",
                "image_removed": False,
                "langs_updated": [],
                "page_removed": False,
            }
            with self._get_save_lock():
                if page_index is not None:
                    pages_path = task_dir / "pages.json"
                    if not pages_path.is_file():
                        self._send_error_json(404, "not_found", "pages.json not found")
                        return
                    pages_data = json.loads(pages_path.read_text(encoding="utf-8"))
                    pages = pages_data.get("pages") if isinstance(pages_data, dict) else None
                    if (
                        not isinstance(pages, list)
                        or not isinstance(page_index, int)
                        or page_index < 0
                        or page_index >= len(pages)
                    ):
                        self._send_error_json(400, "invalid_request", "Invalid page index")
                        return
                    pages.pop(page_index)
                    remaining_ids = set()
                    for idx, pg in enumerate(pages):
                        if isinstance(pg, dict):
                            pg["index"] = idx
                            for blk in pg.get("blocks") or []:
                                if isinstance(blk, dict) and blk.get("id"):
                                    remaining_ids.add(blk["id"])
                    block_ids -= remaining_ids
                    tmp_pp = pages_path.with_name(f".{pages_path.name}.tmp.{os.getpid()}")
                    tmp_pp.write_text(
                        json.dumps(pages_data, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    os.replace(tmp_pp, pages_path)
                    result["page_removed"] = True

                if clean_name and "/" not in clean_name and "\\" not in clean_name:
                    for sub in ("clean", "clean_v2"):
                        cp = sc.confine(f"{sub}/{clean_name}", task_dir)
                        if cp is not None and cp.is_file():
                            cp.unlink()
                            result["image_removed"] = True

                trans_dir = task_dir / "translations"
                if block_ids and trans_dir.is_dir():
                    for f in trans_dir.iterdir():
                        if f.suffix != ".json" or not f.is_file():
                            continue
                        try:
                            data = json.loads(f.read_text(encoding="utf-8"))
                        except Exception:
                            continue
                        if not isinstance(data, dict):
                            continue
                        if f.name.endswith(".layout.json"):
                            blocks_map = data.get("blocks") if isinstance(data.get("blocks"), dict) else data
                            removed = [bid for bid in block_ids if bid in blocks_map]
                            if removed:
                                for bid in removed:
                                    blocks_map.pop(bid, None)
                                f.write_text(
                                    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                                )
                            continue
                        removed = [bid for bid in block_ids if bid in data]
                        if removed:
                            for bid in removed:
                                data.pop(bid, None)
                            f.write_text(
                                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                            )
                            result["langs_updated"].append(f.stem)
            self._send_json(200, result)
            return

        if path == "/api/image/inpaint-region":
            self._handle_inpaint_region(task_dir, payload)
            return

        if path == "/api/image/inpaint-undo":
            self._handle_inpaint_undo(task_dir, payload)
            return

        # Embedded editor pipeline triggers
        try:
            if path == "/api/editor/redo-page":
                job = self.svc.jobs.submit_redo_page(
                    task_id,
                    int(payload["page_index"]),
                    str(payload["target_lang"]),
                    params=payload.get("params"),
                    context_pages=int(payload.get("context_pages", 3)),
                    retranslate=bool(payload.get("retranslate", True)),
                )
                self._send_json(202, {"job_id": job["job_id"], "status": job["status"]})
                return

            if path == "/api/editor/reclean-page":
                job = self.svc.jobs.submit_reclean_page(
                    task_id,
                    int(payload["page_index"]),
                    redetect=bool(payload.get("redetect", True)),
                    params=payload.get("params"),
                )
                self._send_json(202, {"job_id": job["job_id"], "status": job["status"]})
                return

            if path == "/api/editor/restart-task":
                job = self.svc.jobs.submit_restart(
                    task_id,
                    str(payload["target_lang"]),
                    params=payload.get("params"),
                    keep_story=bool(payload.get("keep_story", True)),
                    keep_edited=bool(payload.get("keep_edited", False)),
                    stop_after=str(payload.get("stop_after", "translate")),
                )
                self._send_json(202, {"job_id": job["job_id"], "status": job["status"]})
                return

            if path == "/api/editor/render":
                job = self.svc.jobs.submit_render(
                    task_id,
                    str(payload["target_lang"]),
                    params=payload.get("params"),
                    pack_cbz=bool(payload.get("pack_cbz", True)),
                    check=bool(payload.get("check", False)),
                )
                self._send_json(202, {"job_id": job["job_id"], "status": job["status"]})
                return
        except (KeyError, ValueError) as exc:
            self._send_error_json(400, "invalid_request", str(exc))
            return

    def _handle_inpaint_region(self, task_dir: Path, payload: Dict[str, Any]) -> None:
        img_name = payload.get("name")
        img_path = self._find_editable_image(task_dir, img_name)
        if img_path is None:
            return
        rect = payload.get("rect") or {}
        ext = img_path.suffix.lower()
        try:
            import numpy as np
            from PIL import Image
            from manga_translator_lite.config import Config, Inpainter
            from manga_translator_lite.inpainting import (
                dispatch as dispatch_inpainting,
                prepare as prepare_inpainting,
            )

            with Image.open(img_path) as img:
                fmt = img.format or ext.lstrip(".").upper()
                image = np.array(img.convert("RGB"))
            h, w = image.shape[:2]
            x = max(0, min(w - 1, int(round(float(rect.get("x", 0))))))
            y = max(0, min(h - 1, int(round(float(rect.get("y", 0))))))
            rw = max(1, int(round(float(rect.get("w", 0)))))
            rh = max(1, int(round(float(rect.get("h", 0)))))
            x2 = max(x + 1, min(w, x + rw))
            y2 = max(y + 1, min(h, y + rh))
            if x2 - x < 4 or y2 - y < 4:
                self._send_error_json(400, "invalid_request", "Region too small")
                return

            pad = max(2, int(round(float(payload.get("pad", 6)))))
            x = max(0, x - pad)
            y = max(0, y - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y:y2, x:x2] = 255

            cfg_file = self.svc.store.data_dir / "config.toml"
            cfg = Config.load(str(cfg_file) if cfg_file.is_file() else None)
            if cfg.inpainter.inpainter == Inpainter.none:
                cfg.inpainter.inpainter = Inpainter.lama_large
            device = self.svc.device_probe()
            if device not in ("cuda", "mps"):
                device = "cpu"

            async def _run():
                await prepare_inpainting(cfg.inpainter.inpainter, device)
                return await dispatch_inpainting(
                    cfg.inpainter.inpainter,
                    image,
                    mask,
                    cfg.inpainter,
                    cfg.inpainter.inpainting_size,
                    device=device,
                )

            gpu_pool = getattr(getattr(self.svc, "jobs", None), "_gpu_pool", None)
            with self._get_save_lock():
                undo_dir = task_dir / ".inpaint_undo"
                undo_dir.mkdir(exist_ok=True)
                shutil.copy2(img_path, undo_dir / f"{img_path.parent.name}__{img_path.name}")
                if gpu_pool is not None:
                    result = gpu_pool.submit(lambda: asyncio.run(_run())).result()
                else:
                    result = asyncio.run(_run())
                out = Image.fromarray(result)
                save_kwargs: Dict[str, Any] = {}
                if fmt == "JPEG" or ext in (".jpg", ".jpeg"):
                    fmt = "JPEG"
                    save_kwargs = {"quality": 95, "subsampling": 0, "optimize": True}
                elif fmt == "WEBP" or ext == ".webp":
                    fmt = "WEBP"
                    save_kwargs = {"quality": 85, "method": 6}
                elif fmt == "PNG" or ext == ".png":
                    fmt = "PNG"
                    save_kwargs = {"optimize": True}
                out.save(img_path, format=fmt, **save_kwargs)

            self._send_json(200, {"status": "success", "mtime": os.path.getmtime(img_path)})
        except Exception as exc:
            self._send_error_json(500, "inpaint_failed", str(exc))

    def _handle_inpaint_undo(self, task_dir: Path, payload: Dict[str, Any]) -> None:
        img_name = payload.get("name")
        img_path = self._find_editable_image(task_dir, img_name)
        if img_path is None:
            return
        undo_path = task_dir / ".inpaint_undo" / f"{img_path.parent.name}__{img_path.name}"
        if not undo_path.is_file():
            self._send_error_json(404, "not_found", "No redraw undo available")
            return
        with self._get_save_lock():
            shutil.copy2(undo_path, img_path)
            undo_path.unlink()
        self._send_json(200, {"status": "success", "mtime": os.path.getmtime(img_path)})
