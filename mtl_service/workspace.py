"""Managed single-book workspace store for MTL service (MTL-01).

Directory layout under ``<data_dir>``::

    <data_dir>/
      tasks/
        <task_id>/
          meta.json
          source.cbz
          raw/
            0000.jpg
            0001.png
          clean/
          translations/
          exports/
            CHS.cbz

All operations use only the Python standard library and enforce path
confinement, zip-slip protection, symlink rejection, and atomic directory
promotion so failed uploads never leave partial tasks behind.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import stat
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import server_common as sc

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".gif",
    ".avif",
    ".jxl",
}

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
MAX_PAGE_BYTES = 256 * 1024 * 1024  # 256 MiB per extracted page
MAX_TOTAL_EXTRACT_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB total extracted
MAX_COMIC_PAGES = 5000
STREAM_CHUNK_BYTES = 256 * 1024  # 256 KiB

_TASK_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")


class WorkspaceError(Exception):
    """Base error for managed workspace operations."""


class InvalidCBZError(WorkspaceError):
    """Raised when an uploaded CBZ is malformed, unsafe, or has no images."""


class PayloadTooLargeError(WorkspaceError):
    """Raised when an upload exceeds the configured size cap."""


class TaskNotFoundError(WorkspaceError):
    """Raised when a requested task_id does not exist."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_safe_task_id(task_id: str) -> bool:
    return bool(task_id and _TASK_ID_RE.match(task_id))


def natural_sort_key(text: str) -> List[Any]:
    parts = _NATURAL_SPLIT_RE.split(text.lower())
    key: List[Any] = []
    for part in parts:
        if part.isdigit():
            key.append((0, int(part), part))
        else:
            key.append((1, 0, part))
    return key


def sanitize_filename(name: str, fallback: str = "comic.cbz") -> str:
    if not name:
        return fallback
    cleaned = name.replace("\\", "/").split("/")[-1].strip()
    cleaned = cleaned.replace("\x00", "")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned[:240]


def title_from_filename(filename: str) -> str:
    safe = sanitize_filename(filename, fallback="untitled.cbz")
    stem = Path(safe).stem.strip()
    return stem or "untitled"


def _is_safe_zip_member(name: str) -> bool:
    if not name or "\x00" in name:
        return False
    norm = name.replace("\\", "/")
    if norm.startswith("/") or norm.endswith("/"):
        return False
    parts = norm.split("/")
    for part in parts:
        if not part or part in (".", "..") or part.startswith(".") or part == "__MACOSX":
            return False
    return True


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return bool(mode and stat.S_ISLNK(mode))


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _dir_disk_bytes(root: Path) -> int:
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, fn))
            except OSError:
                pass
    return total


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    with tmp.open("wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class ManagedTaskStore:
    """Thread-safe manager for single-book workspaces under ``data_dir/tasks``."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
        max_page_bytes: int = MAX_PAGE_BYTES,
        max_total_extract_bytes: int = MAX_TOTAL_EXTRACT_BYTES,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.tasks_dir = self.data_dir / "tasks"
        self.max_upload_bytes = max_upload_bytes
        self.max_page_bytes = max_page_bytes
        self.max_total_extract_bytes = max_total_extract_bytes
        self._lock = threading.RLock()

        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_stale_staging()

    def _cleanup_stale_staging(self) -> None:
        if not self.tasks_dir.exists():
            return
        for entry in self.tasks_dir.iterdir():
            if entry.is_dir() and entry.name.startswith(".staging-"):
                shutil.rmtree(entry, ignore_errors=True)

    def task_dir(self, task_id: str) -> Path:
        if not is_safe_task_id(task_id):
            raise TaskNotFoundError(f"Invalid task_id: {task_id!r}")
        resolved = sc.confine(task_id, self.tasks_dir)
        if resolved is None or not (resolved / "meta.json").is_file():
            raise TaskNotFoundError(f"Task not found: {task_id}")
        return resolved

    def create_task_from_stream(
        self,
        stream: BinaryIO,
        *,
        filename: str = "comic.cbz",
        title: Optional[str] = None,
        content_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Stream a CBZ upload into a new managed single-book task directory.

        Validates zip integrity, rejects symlinks and path traversal, extracts
        readable image pages in natural order into ``raw/``, writes ``meta.json``,
        and atomically promotes the staging directory to ``tasks/<task_id>``.
        """
        if content_length is not None and content_length > self.max_upload_bytes:
            raise PayloadTooLargeError(
                f"Upload exceeds limit of {self.max_upload_bytes} bytes"
            )

        safe_name = sanitize_filename(filename, fallback="comic.cbz")
        resolved_title = (title or "").strip() or title_from_filename(safe_name)
        task_id = secrets.token_hex(8)
        staging_dir = self.tasks_dir / f".staging-{task_id}-{secrets.token_hex(4)}"

        try:
            staging_dir.mkdir(parents=True, exist_ok=False)
            raw_dir = staging_dir / "raw"
            raw_dir.mkdir()
            (staging_dir / "clean").mkdir()
            (staging_dir / "translations").mkdir()
            (staging_dir / "exports").mkdir()

            source_cbz = staging_dir / "source.cbz"
            source_bytes, source_sha256 = self._write_stream_to_file(
                stream, source_cbz, content_length=content_length
            )
            pages = self._extract_cbz_images(source_cbz, raw_dir)

            now = utc_now_iso()
            meta: Dict[str, Any] = {
                "task_id": task_id,
                "title": resolved_title,
                "original_filename": safe_name,
                "source_sha256": source_sha256,
                "source_bytes": source_bytes,
                "page_count": len(pages),
                "pages": pages,
                "editor_token": secrets.token_hex(16),
                "params": {},
                "languages": {},
                "created_at": now,
                "updated_at": now,
            }
            _atomic_write_json(staging_dir / "meta.json", meta)

            final_dir = self.tasks_dir / task_id
            with self._lock:
                os.replace(staging_dir, final_dir)
            return meta
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def _write_stream_to_file(
        self,
        stream: BinaryIO,
        dest: Path,
        *,
        content_length: Optional[int] = None,
    ) -> Tuple[int, str]:
        h = hashlib.sha256()
        total = 0
        remaining = content_length
        with dest.open("wb") as out:
            while True:
                to_read = STREAM_CHUNK_BYTES
                if remaining is not None:
                    if remaining <= 0:
                        break
                    to_read = min(to_read, remaining)
                chunk = stream.read(to_read)
                if not chunk:
                    break
                total += len(chunk)
                if total > self.max_upload_bytes:
                    raise PayloadTooLargeError(
                        f"Upload exceeds limit of {self.max_upload_bytes} bytes"
                    )
                out.write(chunk)
                h.update(chunk)
                if remaining is not None:
                    remaining -= len(chunk)
        if total == 0:
            raise InvalidCBZError("Uploaded CBZ is empty")
        return total, h.hexdigest()

    def _extract_cbz_images(self, cbz_path: Path, raw_dir: Path) -> List[Dict[str, Any]]:
        try:
            zf = zipfile.ZipFile(cbz_path, "r")
        except (zipfile.BadZipFile, OSError) as exc:
            raise InvalidCBZError(f"Invalid CBZ archive: {exc}") from exc

        with zf:
            candidates: List[Tuple[str, zipfile.ZipInfo]] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if _is_zip_symlink(info):
                    raise InvalidCBZError(
                        f"CBZ contains forbidden symlink entry: {info.filename}"
                    )
                norm = info.filename.replace("\\", "/")
                if not _is_safe_zip_member(norm):
                    # Ignore macOS metadata/hidden entries silently; reject explicit traversal
                    parts = norm.split("/")
                    if ".." in parts or norm.startswith("/") or "\x00" in norm:
                        raise InvalidCBZError(
                            f"CBZ contains unsafe path entry: {info.filename}"
                        )
                    continue
                ext = Path(norm).suffix.lower()
                if ext not in IMAGE_EXTENSIONS:
                    continue
                if info.file_size > self.max_page_bytes:
                    raise InvalidCBZError(
                        f"Page {norm!r} exceeds per-page size limit ({self.max_page_bytes} bytes)"
                    )
                candidates.append((norm, info))

            if not candidates:
                raise InvalidCBZError("CBZ contains no readable image pages")
            if len(candidates) > MAX_COMIC_PAGES:
                raise InvalidCBZError(
                    f"CBZ exceeds maximum page count ({MAX_COMIC_PAGES})"
                )

            candidates.sort(key=lambda item: natural_sort_key(item[0]))

            pages: List[Dict[str, Any]] = []
            total_extracted = 0
            for idx, (norm_name, info) in enumerate(candidates):
                ext = Path(norm_name).suffix.lower()
                raw_name = f"{idx:04d}{ext}"
                dest = raw_dir / raw_name
                written = 0
                with zf.open(info, "r") as src, dest.open("wb") as dst:
                    while True:
                        buf = src.read(STREAM_CHUNK_BYTES)
                        if not buf:
                            break
                        written += len(buf)
                        total_extracted += len(buf)
                        if written > self.max_page_bytes:
                            raise InvalidCBZError(
                                f"Page {norm_name!r} expanded beyond per-page size limit"
                            )
                        if total_extracted > self.max_total_extract_bytes:
                            raise InvalidCBZError(
                                "CBZ expanded beyond total extraction size limit"
                            )
                        dst.write(buf)
                pages.append(
                    {
                        "index": idx,
                        "raw_name": raw_name,
                        "archive_name": norm_name,
                        "bytes": written,
                    }
                )
            return pages

    def get_task(self, task_id: str, *, include_disk_bytes: bool = False) -> Dict[str, Any]:
        with self._lock:
            tdir = self.task_dir(task_id)
            meta = json.loads((tdir / "meta.json").read_text(encoding="utf-8"))
            if include_disk_bytes:
                meta["disk_bytes"] = _dir_disk_bytes(tdir)
            return meta

    def update_task_meta(self, task_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            tdir = self.task_dir(task_id)
            meta_path = tdir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta.update(updates)
            meta["updated_at"] = utc_now_iso()
            _atomic_write_json(meta_path, meta)
            return meta

    def update_language_status(
        self, task_id: str, lang: str, fields: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Atomically merge status fields into ``meta.json['languages'][lang]``."""
        if not sc.is_safe_lang(lang):
            raise ValueError(f"Invalid language code: {lang!r}")
        with self._lock:
            tdir = self.task_dir(task_id)
            meta_path = tdir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            langs = meta.setdefault("languages", {})
            entry = langs.setdefault(lang, {})
            entry.update(fields)
            entry["updated_at"] = utc_now_iso()
            meta["updated_at"] = entry["updated_at"]
            _atomic_write_json(meta_path, meta)
            return meta

    def list_tasks(
        self, *, limit: int = 50, offset: int = 0
    ) -> Tuple[List[Dict[str, Any]], int]:
        with self._lock:
            items: List[Dict[str, Any]] = []
            if self.tasks_dir.exists():
                for entry in self.tasks_dir.iterdir():
                    if not entry.is_dir() or entry.name.startswith("."):
                        continue
                    meta_path = entry / "meta.json"
                    if not meta_path.is_file():
                        continue
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    items.append(
                        {
                            "task_id": meta.get("task_id", entry.name),
                            "title": meta.get("title", ""),
                            "original_filename": meta.get("original_filename", ""),
                            "page_count": meta.get("page_count", 0),
                            "languages": sorted(list((meta.get("languages") or {}).keys())),
                            "disk_bytes": _dir_disk_bytes(entry),
                            "created_at": meta.get("created_at", ""),
                            "updated_at": meta.get("updated_at", ""),
                        }
                    )
            items.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
            total = len(items)
            safe_offset = max(0, offset)
            safe_limit = max(1, min(limit, 200))
            return items[safe_offset : safe_offset + safe_limit], total

    def export_cbz_path(self, task_id: str, lang: str) -> Path:
        if not sc.is_safe_lang(lang):
            raise ValueError(f"Invalid language code: {lang!r}")
        tdir = self.task_dir(task_id)
        resolved = sc.confine(f"exports/{lang}.cbz", tdir)
        if resolved is None:
            raise ValueError(f"Invalid export path for language: {lang!r}")
        return resolved

    def save_export_cbz(
        self, task_id: str, lang: str, src_path: str | Path
    ) -> Dict[str, Any]:
        """Atomically publish a rendered CBZ into ``exports/<lang>.cbz``."""
        src = Path(src_path)
        if not src.is_file():
            raise FileNotFoundError(f"Export source not found: {src}")
        with zipfile.ZipFile(src, "r") as zf:
            if zf.testzip() is not None:
                raise InvalidCBZError("Export CBZ failed zip integrity check")

        with self._lock:
            dest = self.export_cbz_path(task_id, lang)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f".{dest.name}.{secrets.token_hex(4)}.tmp")
            shutil.copyfile(src, tmp)
            sha256 = compute_file_sha256(tmp)
            size = tmp.stat().st_size
            os.replace(tmp, dest)

            tdir = self.task_dir(task_id)
            meta_path = tdir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            langs = meta.setdefault("languages", {})
            entry = langs.setdefault(lang, {})
            entry.update(
                {
                    "export_path": f"exports/{lang}.cbz",
                    "export_bytes": size,
                    "export_sha256": sha256,
                    "exported_at": utc_now_iso(),
                }
            )
            meta["updated_at"] = utc_now_iso()
            _atomic_write_json(meta_path, meta)
            return {"path": dest, "bytes": size, "sha256": sha256}

    def get_export_cbz(self, task_id: str, lang: str) -> Optional[Tuple[Path, int, str]]:
        """Return ``(path, size, sha256)`` for an existing exported CBZ, or None."""
        with self._lock:
            path = self.export_cbz_path(task_id, lang)
            if not path.is_file():
                return None
            size = path.stat().st_size
            meta = self.get_task(task_id)
            lang_info = (meta.get("languages") or {}).get(lang) or {}
            sha256 = lang_info.get("export_sha256")
            if not sha256 or lang_info.get("export_bytes") != size:
                sha256 = compute_file_sha256(path)
            return path, size, sha256

    def delete_task(self, task_id: str) -> int:
        """Delete a managed task directory and return freed bytes."""
        with self._lock:
            tdir = self.task_dir(task_id)
            freed = _dir_disk_bytes(tdir)
            shutil.rmtree(tdir)
            return freed

    def count_tasks(self) -> int:
        with self._lock:
            if not self.tasks_dir.exists():
                return 0
            return sum(
                1
                for entry in self.tasks_dir.iterdir()
                if entry.is_dir()
                and not entry.name.startswith(".")
                and (entry / "meta.json").is_file()
            )

    def find_task_by_editor_token(self, token: str) -> Optional[Tuple[str, Path, Dict[str, Any]]]:
        """Resolve a per-task ``editor_token`` to ``(task_id, task_dir, meta)``."""
        if not token or not isinstance(token, str):
            return None
        with self._lock:
            if not self.tasks_dir.exists():
                return None
            for entry in self.tasks_dir.iterdir():
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                meta_path = entry / "meta.json"
                if not meta_path.is_file():
                    continue
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                stored = str(meta.get("editor_token") or "")
                if stored and secrets.compare_digest(stored, token):
                    return str(meta.get("task_id", entry.name)), entry, meta
            return None
