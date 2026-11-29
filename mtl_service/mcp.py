"""Streamable HTTP MCP server (JSON-RPC 2.0) for Manga Translator Lite.

Implemented using only the Python standard library so it works cleanly on
Python 3.9+ without pulling heavy dependencies. Supports:
  - initialize
  - notifications/initialized
  - ping
  - tools/list
  - tools/call
"""
from __future__ import annotations

import json
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Tuple

import server_common as sc
from mtl_service import SERVICE_VERSION
from mtl_service.jobs import JobManager, JobNotFoundError, compute_qa_summary
from mtl_service.params import build_capabilities
from mtl_service.workspace import ManagedTaskStore, TaskNotFoundError

MCP_PROTOCOL_VERSION = "2025-03-26"


def _tool_def(
    name: str,
    description: str,
    properties: Dict[str, Any],
    required: Optional[List[str]] = None,
    *,
    read_only: bool = False,
    destructive: bool = False,
) -> Dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required or [],
        },
        "annotations": {
            "readOnlyHint": read_only,
            "destructiveHint": destructive,
        },
    }


TOOLS: List[Dict[str, Any]] = [
    _tool_def(
        "get_capabilities",
        "Return MTL service version, device, supported languages, detectors, OCR engines, presets, and parameter schema.",
        {},
        read_only=True,
    ),
    _tool_def(
        "list_tasks",
        "List managed single-book translation tasks.",
        {
            "limit": {"type": "integer", "default": 50},
            "offset": {"type": "integer", "default": 0},
        },
        read_only=True,
    ),
    _tool_def(
        "get_task",
        "Get detailed metadata and disk usage for a single managed task.",
        {"task_id": {"type": "string"}},
        required=["task_id"],
        read_only=True,
    ),
    _tool_def(
        "delete_task",
        "Permanently delete a managed task workspace and free its disk space.",
        {"task_id": {"type": "string"}},
        required=["task_id"],
        destructive=True,
    ),
    _tool_def(
        "run_pipeline",
        "Run single-book pipeline (extract -> translate -> optional render) asynchronously.",
        {
            "task_id": {"type": "string"},
            "target_lang": {"type": "string"},
            "stop_after": {
                "type": "string",
                "enum": ["extract", "translate", "render"],
                "default": "translate",
            },
            "params": {"type": "object"},
        },
        required=["task_id", "target_lang"],
    ),
    _tool_def(
        "run_extract",
        "Run detection, OCR, and inpainting for a managed task.",
        {
            "task_id": {"type": "string"},
            "params": {"type": "object"},
            "overwrite": {"type": "boolean", "default": False},
        },
        required=["task_id"],
    ),
    _tool_def(
        "run_translate",
        "Translate extracted text blocks into target_lang while preserving edited blocks.",
        {
            "task_id": {"type": "string"},
            "target_lang": {"type": "string"},
            "params": {"type": "object"},
            "start_index": {"type": "integer"},
            "overwrite": {"type": "boolean", "default": False},
        },
        required=["task_id", "target_lang"],
    ),
    _tool_def(
        "run_review",
        "Run optional whole-work story-context translation review.",
        {
            "task_id": {"type": "string"},
            "target_lang": {"type": "string"},
            "params": {"type": "object"},
            "overwrite": {"type": "boolean", "default": False},
        },
        required=["task_id", "target_lang"],
    ),
    _tool_def(
        "run_render",
        "Render translations onto clean images and pack exports/<target_lang>.cbz.",
        {
            "task_id": {"type": "string"},
            "target_lang": {"type": "string"},
            "params": {"type": "object"},
            "pack_cbz": {"type": "boolean", "default": True},
            "check": {"type": "boolean", "default": False},
        },
        required=["task_id", "target_lang"],
    ),
    _tool_def(
        "restart_task",
        "Restart a whole book with adjusted parameters; optionally preserve story.txt or hand-edited blocks.",
        {
            "task_id": {"type": "string"},
            "target_lang": {"type": "string"},
            "params": {"type": "object"},
            "keep_story": {"type": "boolean", "default": True},
            "keep_edited": {"type": "boolean", "default": False},
            "stop_after": {
                "type": "string",
                "enum": ["extract", "translate", "render"],
                "default": "translate",
            },
        },
        required=["task_id", "target_lang"],
        destructive=True,
    ),
    _tool_def(
        "redo_page",
        "Re-extract and re-translate a single page using preceding-page context without cascading to later pages.",
        {
            "task_id": {"type": "string"},
            "page_index": {"type": "integer", "minimum": 0},
            "target_lang": {"type": "string"},
            "params": {"type": "object"},
            "context_pages": {"type": "integer", "minimum": 0, "default": 3},
            "retranslate": {"type": "boolean", "default": True},
        },
        required=["task_id", "page_index", "target_lang"],
    ),
    _tool_def(
        "reclean_page",
        "Re-erase residual source text on a single page without modifying blocks or translations.",
        {
            "task_id": {"type": "string"},
            "page_index": {"type": "integer", "minimum": 0},
            "redetect": {"type": "boolean", "default": True},
            "params": {"type": "object"},
        },
        required=["task_id", "page_index"],
    ),
    _tool_def(
        "get_qa_summary",
        "Return translation coverage, overflow blocks, small-font blocks, and problem pages.",
        {
            "task_id": {"type": "string"},
            "target_lang": {"type": "string"},
        },
        required=["task_id", "target_lang"],
        read_only=True,
    ),
    _tool_def(
        "get_editor_url",
        "Return the relative editor URL and task token for embedding editor.html.",
        {
            "task_id": {"type": "string"},
            "target_lang": {"type": "string"},
            "embed": {"type": "boolean", "default": True},
        },
        required=["task_id", "target_lang"],
        read_only=True,
    ),
    _tool_def(
        "get_job",
        "Query asynchronous job progress, status, and result.",
        {"job_id": {"type": "string"}},
        required=["job_id"],
        read_only=True,
    ),
    _tool_def(
        "cancel_job",
        "Request cancellation of a queued or running job.",
        {"job_id": {"type": "string"}},
        required=["job_id"],
    ),
]


class MCPDispatcher:
    """Stateless JSON-RPC 2.0 MCP handler backed by ManagedTaskStore & JobManager."""

    def __init__(
        self,
        store: ManagedTaskStore,
        jobs: JobManager,
        *,
        device_probe: Callable[[], str],
    ) -> None:
        self.store = store
        self.jobs = jobs
        self.device_probe = device_probe

    def handle_jsonrpc(self, raw_body: bytes) -> Tuple[int, Optional[Dict[str, Any]]]:
        """Process a single JSON-RPC 2.0 request and return ``(http_status, response_obj)``."""
        try:
            msg = json.loads(raw_body.decode("utf-8"))
        except Exception:
            return 200, self._rpc_error(None, -32700, "Parse error: invalid JSON")

        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or "method" not in msg:
            return 200, self._rpc_error(
                msg.get("id") if isinstance(msg, dict) else None,
                -32600,
                "Invalid JSON-RPC 2.0 request",
            )

        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        # Notifications have no id -> 202 Accepted with empty body
        if req_id is None:
            return 202, None

        if method == "initialize":
            return 200, self._rpc_result(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "manga-translator-lite",
                        "version": SERVICE_VERSION,
                    },
                },
            )

        if method == "ping":
            return 200, self._rpc_result(req_id, {})

        if method == "tools/list":
            return 200, self._rpc_result(req_id, {"tools": TOOLS})

        if method == "tools/call":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                return 200, self._rpc_error(req_id, -32602, "tools/call requires string 'name'")
            tool_name = params["name"]
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return 200, self._rpc_error(req_id, -32602, "tools/call 'arguments' must be an object")
            return 200, self._rpc_result(req_id, self._call_tool(tool_name, arguments))

        return 200, self._rpc_error(req_id, -32601, f"Method not found: {method}")

    def _rpc_result(self, req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _rpc_error(self, req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def _ok(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
            "structuredContent": data,
            "isError": False,
        }

    def _err(self, code: str, message: str) -> Dict[str, Any]:
        payload = {"error": code, "message": message}
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "structuredContent": payload,
            "isError": True,
        }

    def _call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if name == "get_capabilities":
                return self._ok(
                    build_capabilities(
                        device=self.device_probe(),
                        data_dir=self.store.data_dir,
                    )
                )

            if name == "list_tasks":
                tasks, total = self.store.list_tasks(
                    limit=int(args.get("limit", 50)),
                    offset=int(args.get("offset", 0)),
                )
                return self._ok({"tasks": tasks, "total": total})

            if name == "get_task":
                task_id = str(args["task_id"])
                return self._ok(self.store.get_task(task_id, include_disk_bytes=True))

            if name == "delete_task":
                task_id = str(args["task_id"])
                freed = self.store.delete_task(task_id)
                return self._ok({"deleted": True, "task_id": task_id, "freed_bytes": freed})

            if name == "run_pipeline":
                job = self.jobs.submit_pipeline(
                    str(args["task_id"]),
                    str(args["target_lang"]),
                    stop_after=str(args.get("stop_after", "translate")),
                    params=args.get("params"),
                )
                return self._ok({"job_id": job["job_id"], "status": job["status"]})

            if name == "run_extract":
                job = self.jobs.submit_extract(
                    str(args["task_id"]),
                    params=args.get("params"),
                    overwrite=bool(args.get("overwrite", False)),
                )
                return self._ok({"job_id": job["job_id"], "status": job["status"]})

            if name == "run_translate":
                job = self.jobs.submit_translate(
                    str(args["task_id"]),
                    str(args["target_lang"]),
                    params=args.get("params"),
                    start_index=args.get("start_index"),
                    overwrite=bool(args.get("overwrite", False)),
                )
                return self._ok({"job_id": job["job_id"], "status": job["status"]})

            if name == "run_review":
                job = self.jobs.submit_review(
                    str(args["task_id"]),
                    str(args["target_lang"]),
                    params=args.get("params"),
                    overwrite=bool(args.get("overwrite", False)),
                )
                return self._ok({"job_id": job["job_id"], "status": job["status"]})

            if name == "run_render":
                job = self.jobs.submit_render(
                    str(args["task_id"]),
                    str(args["target_lang"]),
                    params=args.get("params"),
                    pack_cbz=bool(args.get("pack_cbz", True)),
                    check=bool(args.get("check", False)),
                )
                return self._ok({"job_id": job["job_id"], "status": job["status"]})

            if name == "restart_task":
                job = self.jobs.submit_restart(
                    str(args["task_id"]),
                    str(args["target_lang"]),
                    params=args.get("params"),
                    keep_story=bool(args.get("keep_story", True)),
                    keep_edited=bool(args.get("keep_edited", False)),
                    stop_after=str(args.get("stop_after", "translate")),
                )
                return self._ok({"job_id": job["job_id"], "status": job["status"]})

            if name == "redo_page":
                job = self.jobs.submit_redo_page(
                    str(args["task_id"]),
                    int(args["page_index"]),
                    str(args["target_lang"]),
                    params=args.get("params"),
                    context_pages=int(args.get("context_pages", 3)),
                    retranslate=bool(args.get("retranslate", True)),
                )
                return self._ok({"job_id": job["job_id"], "status": job["status"]})

            if name == "reclean_page":
                job = self.jobs.submit_reclean_page(
                    str(args["task_id"]),
                    int(args["page_index"]),
                    redetect=bool(args.get("redetect", True)),
                    params=args.get("params"),
                )
                return self._ok({"job_id": job["job_id"], "status": job["status"]})

            if name == "get_qa_summary":
                task_id = str(args["task_id"])
                target_lang = str(args["target_lang"])
                if not sc.is_safe_lang(target_lang):
                    raise ValueError(f"Invalid target_lang: {target_lang!r}")
                tdir = self.store.task_dir(task_id)
                return self._ok(compute_qa_summary(tdir, target_lang))

            if name == "get_editor_url":
                task_id = str(args["task_id"])
                target_lang = str(args["target_lang"])
                if not sc.is_safe_lang(target_lang):
                    raise ValueError(f"Invalid target_lang: {target_lang!r}")
                embed = bool(args.get("embed", True))
                meta = self.store.get_task(task_id)
                token = meta["editor_token"]
                qs = urllib.parse.urlencode(
                    {
                        "t": token,
                        "lang": target_lang,
                        "embed": "1" if embed else "0",
                    }
                )
                return self._ok(
                    {
                        "relative_url": f"/editor?{qs}",
                        "task_token": token,
                    }
                )

            if name == "get_job":
                return self._ok(self.jobs.get_job(str(args["job_id"])))

            if name == "cancel_job":
                return self._ok(self.jobs.cancel_job(str(args["job_id"])))

            return self._err("unknown_tool", f"Unknown tool: {name}")
        except KeyError as exc:
            return self._err("invalid_params", f"Missing required argument: {exc}")
        except TaskNotFoundError as exc:
            return self._err("task_not_found", str(exc))
        except JobNotFoundError as exc:
            return self._err("job_not_found", str(exc))
        except ValueError as exc:
            return self._err("invalid_params", str(exc))
        except Exception as exc:
            return self._err("internal_error", str(exc))
