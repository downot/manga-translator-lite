"""Comprehensive tests for MTL-02 (MCP + jobs), MTL-03 (restart + redo_page), and MTL-04 (embedded editor)."""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from mtl_service.http_server import MTLRequestHandler, MTLServiceState
from mtl_service.jobs import (
    PipelineBackend,
    ProgressCallback,
    build_single_page_redo_context,
    compute_qa_summary,
    pack_dir_to_cbz,
)
from mtl_service.params import resolve_params
from mtl_service.workspace import ManagedTaskStore


def _make_cbz_bytes(entries: List[Tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


class _FakeSocket:
    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self._out = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._in if "r" in mode else self._out

    def sendall(self, data: bytes) -> None:
        self._out.write(data)

    def close(self) -> None:
        pass

    def response_bytes(self) -> bytes:
        return self._out.getvalue()


class _FakeRespSock:
    def __init__(self, raw: bytes) -> None:
        self._buf = io.BytesIO(raw)

    def makefile(self, mode: str, *args, **kwargs):
        return self._buf


def _req(
    state: MTLServiceState,
    path: str,
    *,
    method: str = "GET",
    token: Optional[str] = None,
    json_body: Optional[Dict[str, Any]] = None,
    raw_body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    hdrs = dict(headers or {})
    if token is not None:
        hdrs["Authorization"] = f"Bearer {token}"
    if json_body is not None:
        body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    else:
        body = raw_body or b""
    if json_body is not None or raw_body is not None:
        hdrs.setdefault("Content-Length", str(len(body)))
    hdrs.setdefault("Host", "127.0.0.1:8765")
    hdrs.setdefault("Connection", "close")

    lines = [f"{method} {path} HTTP/1.1"]
    for k, v in hdrs.items():
        lines.append(f"{k}: {v}")
    raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body

    sock = _FakeSocket(raw_req)
    MTLRequestHandler(sock, ("127.0.0.1", 0), state)  # type: ignore[arg-type]

    resp = http.client.HTTPResponse(_FakeRespSock(sock.response_bytes()))
    resp.begin()
    return resp.status, dict(resp.getheaders()), resp.read()


def _mcp_call(
    state: MTLServiceState,
    token: str,
    method: str,
    params: Optional[Dict[str, Any]] = None,
    req_id: int = 1,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        payload["id"] = req_id
    if params is not None:
        payload["params"] = params
    st, _, body = _req(state, "/mcp", method="POST", token=token, json_body=payload)
    return st, (json.loads(body) if body else None)


def _wait_job(state: MTLServiceState, token: str, job_id: str, timeout: float = 5.0) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        _, resp = _mcp_call(
            state, token, "tools/call", {"name": "get_job", "arguments": {"job_id": job_id}}
        )
        assert resp is not None
        job = resp["result"]["structuredContent"]
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


class FakePipelineBackend(PipelineBackend):
    """Deterministic in-memory pipeline backend for testing MTL-02/03/04 end-to-end."""

    def __init__(self, store: ManagedTaskStore) -> None:
        self.store = store
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.last_redo_context: Optional[List[List[str]]] = None

    def extract(self, task_dir: Path, params: Dict[str, Any], *, overwrite: bool, cancel_event: threading.Event, on_progress: ProgressCallback) -> Dict[str, Any]:
        self.calls.append(("extract", {"params": dict(params), "overwrite": overwrite}))
        raw_imgs = sorted((task_dir / "raw").iterdir())
        pages = []
        for idx, img in enumerate(raw_imgs):
            clean_name = f"{idx:04d}_{img.stem}.png"
            (task_dir / "clean" / clean_name).write_bytes(b"\x89PNG-clean-" + str(idx).encode())
            pages.append(
                {
                    "index": idx,
                    "name": img.name,
                    "original": img.name,
                    "clean": f"clean/{clean_name}",
                    "size": [800, 1200],
                    "no_text": False,
                    "blocks": [
                        {
                            "id": f"p{idx:04d}_b000",
                            "text": f"原文第{idx}页",
                            "bbox": [10, 10, 100, 50],
                            "polygon": [[10, 10], [110, 10], [110, 60], [10, 60]],
                            "font_size": 24,
                        }
                    ],
                }
            )
        doc = {
            "version": 2,
            "task_name": task_dir.name,
            "target_lang": params.get("target_lang", "CHS"),
            "box_scale": params.get("box_scale", 1.0),
            "pages": pages,
        }
        (task_dir / "pages.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        on_progress("extract", 1.0, len(pages), len(pages), "Extracted")
        return {"page_count": len(pages)}

    def translate(self, task_dir: Path, target_lang: str, params: Dict[str, Any], *, start_index: Optional[int], overwrite: bool, cancel_event: threading.Event, on_progress: ProgressCallback) -> Dict[str, Any]:
        self.calls.append(("translate", {"target_lang": target_lang, "params": dict(params), "overwrite": overwrite}))
        doc = json.loads((task_dir / "pages.json").read_text(encoding="utf-8"))
        tp = task_dir / "translations" / f"{target_lang}.json"
        existing = json.loads(tp.read_text(encoding="utf-8")) if tp.is_file() else {}
        for page in doc["pages"]:
            for blk in page["blocks"]:
                bid = blk["id"]
                if not overwrite and bid in existing and existing[bid].get("edited"):
                    continue
                existing[bid] = {"text": f"[{target_lang}] 译文:{blk['text']}", "edited": False}
        tp.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        on_progress("translate", 1.0, len(doc["pages"]), len(doc["pages"]), "Translated")
        return {"target_lang": target_lang, "translated": len(existing)}

    def review(self, task_dir: Path, target_lang: str, params: Dict[str, Any], *, overwrite: bool, cancel_event: threading.Event, on_progress: ProgressCallback) -> Dict[str, Any]:
        self.calls.append(("review", {"target_lang": target_lang}))
        (task_dir / "translations" / f"{target_lang}.reviewed").write_text("ok", encoding="utf-8")
        return {"target_lang": target_lang, "reviewed": True}

    def render(self, task_dir: Path, target_lang: str, params: Dict[str, Any], *, pack_cbz: bool, check: bool, cancel_event: threading.Event, on_progress: ProgressCallback) -> Dict[str, Any]:
        self.calls.append(("render", {"target_lang": target_lang, "pack_cbz": pack_cbz}))
        out_dir = task_dir / "_tmp_out"
        out_dir.mkdir(exist_ok=True)
        for idx in range(3):
            (out_dir / f"{idx + 1:04d}.png").write_bytes(f"rendered-{target_lang}-{idx}".encode())
        tmp_cbz = task_dir / f"_tmp_{target_lang}.cbz"
        count = pack_dir_to_cbz(out_dir, tmp_cbz)
        saved = self.store.save_export_cbz(task_dir.name, target_lang, tmp_cbz)
        tmp_cbz.unlink()
        return {"rendered_pages": count, "export_bytes": saved["bytes"], "export_sha256": saved["sha256"]}

    def restart_task(self, task_dir: Path, target_lang: str, params: Dict[str, Any], *, keep_story: bool, keep_edited: bool, stop_after: str, cancel_event: threading.Event, on_progress: ProgressCallback) -> Dict[str, Any]:
        self.calls.append(("restart", {"keep_story": keep_story, "keep_edited": keep_edited, "params": dict(params)}))
        if not keep_story and (task_dir / "story.txt").is_file():
            (task_dir / "story.txt").unlink()
        if not keep_edited:
            tp = task_dir / "translations" / f"{target_lang}.json"
            if tp.is_file():
                tp.unlink()
        self.extract(task_dir, params, overwrite=True, cancel_event=cancel_event, on_progress=on_progress)
        if stop_after in ("translate", "render"):
            self.translate(task_dir, target_lang, params, start_index=None, overwrite=not keep_edited, cancel_event=cancel_event, on_progress=on_progress)
        return {"restarted": True, "keep_story": keep_story, "keep_edited": keep_edited}

    def redo_page(self, task_dir: Path, page_index: int, target_lang: str, params: Dict[str, Any], *, context_pages: int, retranslate: bool, cancel_event: threading.Event, on_progress: ProgressCallback) -> Dict[str, Any]:
        self.calls.append(("redo_page", {"page_index": page_index, "target_lang": target_lang, "params": dict(params), "context_pages": context_pages}))
        doc = json.loads((task_dir / "pages.json").read_text(encoding="utf-8"))
        tp = task_dir / "translations" / f"{target_lang}.json"
        translations = json.loads(tp.read_text(encoding="utf-8")) if tp.is_file() else {}

        # Capture exact preceding context built by production helper
        self.last_redo_context = build_single_page_redo_context(
            doc["pages"], translations, page_index, context_pages=context_pages
        )

        # Update ONLY page_index; never touch page_index + 1
        page = doc["pages"][page_index]
        page["blocks"][0]["text"] = f"重提原文第{page_index}页"
        (task_dir / "pages.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        if retranslate:
            bid = page["blocks"][0]["id"]
            translations[bid] = {"text": f"[{target_lang}] 重译(ctx={len(self.last_redo_context)})", "edited": False}
            tp.write_text(json.dumps(translations, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"page_index": page_index, "context_pages_used": len(self.last_redo_context)}

    def reclean_page(self, task_dir: Path, page_index: int, params: Dict[str, Any], *, redetect: bool, cancel_event: threading.Event, on_progress: ProgressCallback) -> Dict[str, Any]:
        self.calls.append(("reclean_page", {"page_index": page_index, "redetect": redetect}))
        return {"page_index": page_index, "recleaned": True}


@pytest.fixture()
def svc_env(tmp_path: Path):
    store = ManagedTaskStore(tmp_path / "mtl_data")
    backend = FakePipelineBackend(store)
    token = "mcp-secret-token"
    fake_editor = tmp_path / "editor.html"
    fake_editor.write_text("<html><body><h1>Editor</h1></body></html>", encoding="utf-8")
    state = MTLServiceState(
        store,
        auth_token=token,
        backend=backend,
        device_probe=lambda: "mps",
        editor_html_path=fake_editor,
    )
    try:
        yield state, token, store, backend
    finally:
        state.close()


# ---------------------------------------------------------------------------
# Pure helper tests (params, single-page redo context, QA summary)
# ---------------------------------------------------------------------------


def test_resolve_params_merges_preset_overrides_and_extra(tmp_path: Path) -> None:
    (tmp_path / "presets.json").write_text(
        json.dumps([{"id": "custom_fast", "label": "Fast", "params": {"ocr": "32px", "box_scale": 1.2}}]),
        encoding="utf-8",
    )
    resolved = resolve_params(
        {"preset": "custom_fast", "detector": "ctd"},
        {"secondary_detector": "rtdetr", "extra": {"detector.text_threshold": 0.2}},
        data_dir=tmp_path,
    )
    assert resolved["ocr"] == "32px"
    assert resolved["box_scale"] == 1.2
    assert resolved["secondary_detector"] == "rtdetr"
    assert resolved["extra"]["detector.text_threshold"] == 0.2

    with pytest.raises(ValueError):
        resolve_params({}, {"detector": "bogus_detector"})
    with pytest.raises(ValueError):
        resolve_params({}, {"box_scale": 10.0})


def test_single_page_redo_context_respects_chapters_and_never_leaks_future_pages() -> None:
    pages = [
        {"index": 0, "chapter_start": True, "blocks": [{"id": "p0_b0", "text": "ch1-p0"}]},
        {"index": 1, "blocks": [{"id": "p1_b0", "text": "ch1-p1"}]},
        {"index": 2, "chapter_start": True, "blocks": [{"id": "p2_b0", "text": "ch2-p2"}]},
        {"index": 3, "no_text": True, "blocks": []},
        {"index": 4, "blocks": [{"id": "p4_b0", "text": "ch2-p4"}]},
        {"index": 5, "blocks": [{"id": "p5_b0", "text": "ch2-p5-target"}]},
        {"index": 6, "blocks": [{"id": "p6_b0", "text": "ch2-p6-future"}]},
    ]
    translations = {
        "p0_b0": {"text": "T0"},
        "p1_b0": {"text": "T1"},
        "p2_b0": {"text": "T2"},
        "p4_b0": {"text": "T4"},
        "p5_b0": {"text": "T5"},
        "p6_b0": {"text": "T6"},
    }

    # Redoing page 5 with context_pages=3 should get page 2 and page 4 (skipping no_text page 3, stopping at chapter_start page 2)
    ctx = build_single_page_redo_context(pages, translations, page_index=5, context_pages=3)
    assert ctx == [["ch2-p2 => T2"], ["ch2-p4 => T4"]]

    # Redoing chapter_start page 2 must NOT pull in chapter 1 (pages 0..1)
    assert build_single_page_redo_context(pages, translations, page_index=2, context_pages=3) == []


def test_compute_qa_summary_counts_untranslated_and_overflow(tmp_path: Path) -> None:
    tdir = tmp_path / "task"
    (tdir / "translations").mkdir(parents=True)
    (tdir / "pages.json").write_text(
        json.dumps(
            {
                "pages": [
                    {"index": 0, "blocks": [{"id": "b0", "text": "a"}, {"id": "b1", "text": "b"}]},
                    {"index": 1, "blocks": [{"id": "b2", "text": "c"}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    (tdir / "translations" / "CHS.json").write_text(
        json.dumps({"b0": {"text": "甲"}, "b2": {"text": "丙"}}),
        encoding="utf-8",
    )
    (tdir / "render_report.json").write_text(
        json.dumps({"blocks": {"b0": {"overflow": True}, "b2": {"small_font": True}}}),
        encoding="utf-8",
    )
    qa = compute_qa_summary(tdir, "CHS")
    assert qa["total_pages"] == 2
    assert qa["translated_blocks"] == 2
    assert qa["untranslated_blocks"] == 1
    assert qa["overflow_blocks"] == 1
    assert qa["small_font_blocks"] == 1
    assert len(qa["problem_pages"]) == 2


# ---------------------------------------------------------------------------
# End-to-end MCP (MTL-02 + MTL-03) & Embedded Editor (MTL-04) tests
# ---------------------------------------------------------------------------


def test_mcp_protocol_handshake_and_full_pipeline_redo_restart_flow(svc_env) -> None:
    state, token, store, backend = svc_env

    # Unauthorized MCP call -> 401
    st, _, _ = _req(state, "/mcp", method="POST", json_body={"jsonrpc": "2.0", "id": 1, "method": "ping"})
    assert st == 401

    # Initialize + notification + tools/list
    st, init_resp = _mcp_call(state, token, "initialize", {})
    assert st == 200
    assert init_resp["result"]["serverInfo"]["name"] == "manga-translator-lite"

    st, notif_resp = _mcp_call(state, token, "notifications/initialized", req_id=None)
    assert st == 202
    assert notif_resp is None

    st, list_resp = _mcp_call(state, token, "tools/list")
    assert st == 200
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    for expected in (
        "get_capabilities",
        "run_pipeline",
        "restart_task",
        "redo_page",
        "reclean_page",
        "get_qa_summary",
        "get_editor_url",
        "get_job",
        "cancel_job",
    ):
        assert expected in tool_names

    # Upload a 3-page CBZ via data plane
    cbz = _make_cbz_bytes(
        [
            ("01.png", b"\x89PNG-0"),
            ("02.png", b"\x89PNG-1"),
            ("03.png", b"\x89PNG-2"),
        ]
    )
    st, _, body = _req(
        state,
        "/api/tasks/upload",
        method="POST",
        token=token,
        raw_body=cbz,
        headers={"Content-Type": "application/octet-stream", "X-Filename": "book.cbz"},
    )
    assert st == 201
    task_id = json.loads(body)["task_id"]

    # Run pipeline (stop_after=translate) with custom preset & params
    _, call_resp = _mcp_call(
        state,
        token,
        "tools/call",
        {
            "name": "run_pipeline",
            "arguments": {
                "task_id": task_id,
                "target_lang": "CHS",
                "stop_after": "translate",
                "params": {"preset": "manga_high_recall", "box_scale": 1.3},
            },
        },
    )
    job_id = call_resp["result"]["structuredContent"]["job_id"]
    job = _wait_job(state, token, job_id)
    assert job["status"] == "completed"

    # Seed story.txt and mark page 2 (index 2) translation as hand-edited
    tdir = store.task_dir(task_id)
    (tdir / "story.txt").write_text("Hero is polite.", encoding="utf-8")
    tr_path = tdir / "translations" / "CHS.json"
    tr_before = json.loads(tr_path.read_text(encoding="utf-8"))
    tr_before["p0002_b000"] = {"text": "人工精修第2页", "edited": True}
    tr_path.write_text(json.dumps(tr_before, ensure_ascii=False), encoding="utf-8")

    # Single-page Redo on page 1: must receive page 0 context and NOT touch page 2
    _, redo_resp = _mcp_call(
        state,
        token,
        "tools/call",
        {
            "name": "redo_page",
            "arguments": {
                "task_id": task_id,
                "page_index": 1,
                "target_lang": "CHS",
                "context_pages": 2,
                "params": {"ocr": "mocr"},
            },
        },
    )
    redo_job = _wait_job(state, token, redo_resp["result"]["structuredContent"]["job_id"])
    assert redo_job["status"] == "completed"
    assert backend.last_redo_context == [["原文第0页 => [CHS] 译文:原文第0页"]]

    tr_after_redo = json.loads(tr_path.read_text(encoding="utf-8"))
    assert tr_after_redo["p0001_b000"]["text"] == "[CHS] 重译(ctx=1)"
    assert tr_after_redo["p0002_b000"] == {"text": "人工精修第2页", "edited": True}

    # Restart task with keep_story=True, keep_edited=False
    _, rs_resp = _mcp_call(
        state,
        token,
        "tools/call",
        {
            "name": "restart_task",
            "arguments": {
                "task_id": task_id,
                "target_lang": "CHS",
                "keep_story": True,
                "keep_edited": False,
                "params": {"detector": "default"},
            },
        },
    )
    rs_job = _wait_job(state, token, rs_resp["result"]["structuredContent"]["job_id"])
    assert rs_job["status"] == "completed"
    assert (tdir / "story.txt").read_text(encoding="utf-8") == "Hero is polite."
    assert store.get_task(task_id)["params"]["detector"] == "default"

    # Render & download exported CBZ with SHA-256 verification
    _, ren_resp = _mcp_call(
        state,
        token,
        "tools/call",
        {"name": "run_render", "arguments": {"task_id": task_id, "target_lang": "CHS", "pack_cbz": True}},
    )
    ren_job = _wait_job(state, token, ren_resp["result"]["structuredContent"]["job_id"])
    assert ren_job["status"] == "completed"

    st, hdrs, dl_bytes = _req(state, f"/api/tasks/{task_id}/exports/CHS.cbz", token=token)
    assert st == 200
    assert hdrs["X-Content-SHA256"] == hashlib.sha256(dl_bytes).hexdigest()


def test_embedded_editor_routes_injection_save_and_job_isolation(svc_env) -> None:
    state, token, store, _ = svc_env

    # Create two tasks to verify cross-task isolation
    cbz = _make_cbz_bytes([("01.png", b"\x89PNG-0")])
    _, _, b1 = _req(state, "/api/tasks/upload", method="POST", token=token, raw_body=cbz)
    _, _, b2 = _req(state, "/api/tasks/upload", method="POST", token=token, raw_body=cbz)
    t1 = json.loads(b1)
    t2 = json.loads(b2)

    # Get editor URL via MCP
    _, url_resp = _mcp_call(
        state,
        token,
        "tools/call",
        {"name": "get_editor_url", "arguments": {"task_id": t1["task_id"], "target_lang": "CHS", "embed": True}},
    )
    rel_url = url_resp["result"]["structuredContent"]["relative_url"]
    assert rel_url.startswith("/editor?")
    assert "embed=1" in rel_url

    # Embedded /editor injects relative-path embed-addon.js into <head>; embed=0 does not
    st, _, html_embed = _req(state, rel_url)
    assert st == 200
    assert b'./api/editor/embed-addon.js' in html_embed

    st, _, html_plain = _req(state, f"/editor?t={t1['editor_token']}&embed=0")
    assert st == 200
    assert b'embed-addon.js' not in html_plain

    st, _, js_bytes = _req(state, "/api/editor/embed-addon.js")
    assert st == 200
    assert b"mtl:request-close" in js_bytes
    assert b"waitUntilSaved" in js_bytes
    assert b"editor-privacy" in js_bytes

    # Startup probes used by editor.html must succeed cleanly and never leak multi-task list
    st, _, me_body = _req(state, "/api/me")
    assert st == 200 and json.loads(me_body)["authenticated"] is False
    st, _, _ = _req(state, f"/api/tasks?t={t1['editor_token']}", token=token)
    assert st == 404
    st, _, _ = _req(state, "/api/tasks", token=token, headers={"X-Editor-Token": t1["editor_token"]})
    assert st == 404
    st, _, _ = _req(state, f"/api/collab/presence?t={t1['editor_token']}")
    assert st == 200
    st, _, _ = _req(state, f"/api/collab/stream?t={t1['editor_token']}")
    assert st == 204

    # Real editor.html endpoints: /api/story/save, /api/layout/save, /api/page/delete
    st, _, _ = _req(
        state,
        f"/api/story/save?t={t1['editor_token']}",
        method="POST",
        raw_body="Protagonist: Akira".encode("utf-8"),
    )
    assert st == 200
    st, _, story_body = _req(state, f"/api/story?t={t1['editor_token']}")
    assert story_body.decode("utf-8") == "Protagonist: Akira"

    st, _, _ = _req(
        state,
        f"/api/layout/save?t={t1['editor_token']}&lang=ENG",
        method="POST",
        json_body={"p0000_b000": {"font_size": 28}},
    )
    assert st == 200
    st, _, layout_body = _req(state, f"/api/layout?t={t1['editor_token']}&lang=ENG")
    assert json.loads(layout_body)["p0000_b000"]["font_size"] == 28

    # Save valid translations + reject malicious pages.json traversal
    st, _, _ = _req(
        state,
        f"/api/save?t={t1['editor_token']}&lang=CHS",
        method="POST",
        json_body={"p0000_b000": {"text": "你好", "edited": True}},
    )
    assert st == 200
    assert "CHS" in store.get_task(t1["task_id"])["languages"]

    st, _, body = _req(state, f"/api/translations?t={t1['editor_token']}&lang=CHS")
    assert st == 200
    assert json.loads(body)["p0000_b000"]["text"] == "你好"

    # Valid pages.json save + /api/page/delete cleanup across languages
    st, _, _ = _req(
        state,
        f"/api/save?t={t1['editor_token']}",
        method="POST",
        json_body={
            "version": 2,
            "pages": [
                {"index": 0, "name": "0000.png", "blocks": [{"id": "p0000_b000", "text": "hi", "bbox": [0, 0, 10, 10], "polygon": [[0,0],[10,0],[10,10],[0,10]]}]},
                {"index": 1, "name": "0001.png", "blocks": []},
            ],
        },
    )
    assert st == 200
    st, _, del_body = _req(
        state,
        f"/api/page/delete?t={t1['editor_token']}",
        method="POST",
        json_body={"page_index": 0, "block_ids": ["p0000_b000"]},
    )
    assert st == 200
    del_res = json.loads(del_body)
    assert del_res["page_removed"] is True
    assert "CHS" in del_res["langs_updated"]

    st, _, _ = _req(
        state,
        f"/api/save?t={t1['editor_token']}",
        method="POST",
        json_body={"pages": [{"index": 0, "name": "../evil.png", "blocks": []}]},
    )
    assert st == 400

    # Trigger render from embedded editor and verify task2 cannot read task1's job
    st, _, rbody = _req(
        state,
        f"/api/editor/render?t={t1['editor_token']}",
        method="POST",
        json_body={"target_lang": "CHS", "pack_cbz": True},
    )
    assert st == 202
    job_id = json.loads(rbody)["job_id"]

    st, _, _ = _req(state, f"/api/editor/job?t={t1['editor_token']}&id={job_id}")
    assert st == 200

    st, _, _ = _req(state, f"/api/editor/job?t={t2['editor_token']}&id={job_id}")
    assert st == 403


def test_real_mtl_pipeline_backend_contract(tmp_path: Path, monkeypatch) -> None:
    """Contract test exercising the real MTLPipelineBackend glue against pipeline modules."""
    import sys
    import types
    import numpy as np
    from PIL import Image

    # Pre-stub heavy model loader subpackages (ocr/detection/inpainting) before importing
    # pipeline.extract so we don't trigger manga_ocr/transformers while testing real pipeline glue.
    async def _noop_async(*args, **kwargs):
        return None

    async def _fake_dispatch_inpaint(inpainter, img_rgb, mask, inp_cfg, size, device="cpu", verbose=False):
        out = img_rgb.copy()
        out[mask > 0] = 255
        return out

    for subpkg_name, extra_attrs in [
        ("manga_translator_lite.detection", {"dispatch": _noop_async, "prepare": _noop_async}),
        ("manga_translator_lite.ocr", {"dispatch": _noop_async, "prepare": _noop_async}),
        ("manga_translator_lite.inpainting", {"dispatch": _fake_dispatch_inpaint, "prepare": _noop_async}),
        ("manga_translator_lite.mask_refinement", {"dispatch": _noop_async}),
    ]:
        stub_mod = types.ModuleType(subpkg_name)
        for k, v in extra_attrs.items():
            setattr(stub_mod, k, v)
        monkeypatch.setitem(sys.modules, subpkg_name, stub_mod)

    import manga_translator_lite.pipeline.extract as ext_mod
    import manga_translator_lite.pipeline.render as ren_mod
    import manga_translator_lite.pipeline.translate as tr_mod
    import manga_translator_lite.translators as translators_pkg
    from manga_translator_lite.pipeline.schema import Block, Page, load_translations
    from mtl_service.jobs import MTLPipelineBackend

    # Create a real 2-page valid PNG CBZ
    def _png_bytes(color: Tuple[int, int, int]) -> bytes:
        b = io.BytesIO()
        Image.new("RGB", (64, 64), color=color).save(b, format="PNG")
        return b.getvalue()

    store = ManagedTaskStore(tmp_path / "mtl_data")
    cbz = _make_cbz_bytes([("01.png", _png_bytes((255, 255, 255))), ("02.png", _png_bytes((240, 240, 240)))])
    meta = store.create_task_from_stream(io.BytesIO(cbz), filename="contract.cbz")
    task_id = meta["task_id"]
    tdir = store.task_dir(task_id)
    (tdir / "story.txt").write_text("Tone: casual.", encoding="utf-8")

    async def _fake_process_image(path, page_idx, cfg, device, ws, verbose=False):
        clean_rel = f"clean/{page_idx:04d}.png"
        clean_abs = Path(ws.root) / clean_rel
        clean_abs.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color=(250, 250, 250)).save(clean_abs, format="PNG")
        return Page(
            index=page_idx,
            name=Path(path).name,
            size=(64, 64),
            original=Path(path).name,
            clean=clean_rel,
            blocks=[
                Block(
                    id=f"p{page_idx:04d}_b000",
                    text=f"テスト{page_idx}",
                    bbox=[4, 4, 40, 20],
                    polygon=[[4, 4], [44, 4], [44, 24], [4, 24]],
                    lines=[[[4, 4], [44, 4], [44, 24], [4, 24]]],
                    font_size=18,
                )
            ],
            no_text=False,
        )

    captured_contexts: List[List[str]] = []
    captured_stories: List[str] = []

    class _StubTranslator:
        def set_story_context(self, s: str) -> None:
            captured_stories.append(s)

        def set_glossary_context(self, g: str) -> None:
            pass

        def set_locked_page_context(self, s: str) -> None:
            pass

        def clear_context(self) -> None:
            pass

        def add_context_page(self, lines: List[str]) -> None:
            captured_contexts.append(list(lines))

        async def translate(self, items, add_context: bool = False) -> None:
            for it in items:
                it.translation = f"译:{it.text}"

    async def _fake_dispatch_det(cfg, det, img_rgb, device, verbose, box_thr, detection_size=None):
        mask = np.zeros(img_rgb.shape[:2], dtype=np.uint8)
        mask[10:20, 10:20] = 255
        return [], mask, mask

    async def _fake_render_task(task_name, work_dir, out_dir, cfg, report_only=False):
        out_p = Path(out_dir) / "0001.png"
        Image.new("RGB", (64, 64), color=(200, 200, 200)).save(out_p, format="PNG")
        return [str(out_p)]

    monkeypatch.setattr(ext_mod, "prepare_detection", _noop_async)
    monkeypatch.setattr(ext_mod, "prepare_ocr", _noop_async)
    monkeypatch.setattr(ext_mod, "prepare_inpainting", _noop_async)
    monkeypatch.setattr(ext_mod, "_process_image", _fake_process_image)
    monkeypatch.setattr(ext_mod, "_dispatch_det", _fake_dispatch_det)
    monkeypatch.setattr(tr_mod, "build_translator", lambda _tcfg: _StubTranslator())
    monkeypatch.setattr(translators_pkg, "build_translator", lambda _tcfg: _StubTranslator())
    monkeypatch.setattr(ren_mod, "_render_task", _fake_render_task)

    backend = MTLPipelineBackend(store)
    ev = threading.Event()
    noop_prog = lambda *a: None

    # 1. Real extract + real translate (_translate_task signature contract)
    ext_res = backend.extract(tdir, {"target_lang": "CHS", "box_scale": 1.25}, overwrite=False, cancel_event=ev, on_progress=noop_prog)
    assert ext_res["page_count"] == 2

    tr_res = backend.translate(tdir, "CHS", {"profile": "manga"}, start_index=None, overwrite=False, cancel_event=ev, on_progress=noop_prog)
    assert tr_res["page_count"] == 2
    assert store.get_task(task_id)["languages"]["CHS"]["state"] == "ready_for_review"

    # 2. Real redo_page on page 1 (verifies _load_story_description(ws.root), profile string, preceding context)
    captured_contexts.clear()
    captured_stories.clear()
    redo_res = backend.redo_page(
        tdir, 1, "CHS", {"profile": "manga"}, context_pages=2, retranslate=True, cancel_event=ev, on_progress=noop_prog
    )
    assert redo_res["translated_blocks"] == 1
    assert any("Tone: casual." in s for s in captured_stories)
    assert captured_contexts == [["テスト0 => 译:テスト0"]]
    saved_tr = load_translations(str(tdir), "CHS")
    assert saved_tr["p0001_b000"].profile == "manga"

    # 2b. Reorder page 1 -> page 0, then redo page 0: must NOT collide with page 1's p0000_b000 translation
    pages_doc = json.loads((tdir / "pages.json").read_text(encoding="utf-8"))
    pages_doc["pages"] = [pages_doc["pages"][1], pages_doc["pages"][0]]
    (tdir / "pages.json").write_text(json.dumps(pages_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    redo_reordered = backend.redo_page(
        tdir, 0, "CHS", {"profile": "manga"}, context_pages=2, retranslate=True, cancel_event=ev, on_progress=noop_prog
    )
    assert redo_reordered["translated_blocks"] == 1
    ws_after = json.loads((tdir / "pages.json").read_text(encoding="utf-8"))
    p0_id = ws_after["pages"][0]["blocks"][0]["id"]
    p1_id = ws_after["pages"][1]["blocks"][0]["id"]
    assert p0_id != p1_id, f"block ID collision after reorder+redo: {p0_id}"
    tr_after = load_translations(str(tdir), "CHS")
    assert tr_after[p1_id].text == "译:テスト0"
    assert tr_after[p0_id].text == "译:テスト0" or tr_after[p0_id].text != ""

    # 3. Real reclean_page in-process (verifies clean.bak.001 backup + inpainting without reclean.py)
    rc_res = backend.reclean_page(tdir, 0, {}, redetect=True, cancel_event=ev, on_progress=noop_prog)
    assert rc_res["recleaned"] is True
    assert (tdir / "clean.bak.001" / "0000.png").is_file()

    # 4. Real render + CBZ export
    ren_res = backend.render(tdir, "CHS", {}, pack_cbz=True, check=False, cancel_event=ev, on_progress=noop_prog)
    assert ren_res["rendered_pages"] == 1
    assert store.get_export_cbz(task_id, "CHS") is not None


def test_editor_chunked_save_and_no_store_headers(svc_env) -> None:
    """POST /api/save accepts Transfer-Encoding: chunked without Content-Length and GETs send no-store."""
    import http.client

    state, token, store, _backend = svc_env
    cbz = _make_cbz_bytes([("01.png", b"\x89PNG-0")])
    st, _, body = _req(
        state,
        "/api/tasks/upload",
        method="POST",
        token=token,
        raw_body=cbz,
        headers={"Content-Type": "application/octet-stream", "X-Filename": "chunked.cbz"},
    )
    assert st == 201
    task_id = json.loads(body)["task_id"]
    ed_tok = store.get_task(task_id)["editor_token"]

    # Send a chunked POST /api/save?lang=CHS without Content-Length
    payload = json.dumps({"p0000_b000": {"text": "chunked edit", "edited": True}}).encode("utf-8")
    conn = http.client.HTTPConnection(state.host, state.port, timeout=10)
    conn.putrequest("POST", f"/api/save?lang=CHS")
    conn.putheader("X-Editor-Token", ed_tok)
    conn.putheader("Transfer-Encoding", "chunked")
    conn.putheader("Content-Type", "application/json")
    conn.endheaders()
    conn.send(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n0\r\n\r\n")
    resp = conn.getresponse()
    resp_body = resp.read()
    conn.close()
    assert resp.status == 200, resp_body

    # Verify saved content is returned with Cache-Control: no-store
    st, hdrs, raw = _req(
        state,
        "/api/translations?lang=CHS",
        headers={"X-Editor-Token": ed_tok},
    )
    assert st == 200
    assert "no-store" in (hdrs.get("Cache-Control") or "")
    assert json.loads(raw)["p0000_b000"]["text"] == "chunked edit"


def test_cover_mode_params_and_capabilities() -> None:
    """cover_mode supports overlay/skip/normal and maps cleanly onto Config.inpainter.cover_mode."""
    import importlib.util

    from mtl_service.params import apply_params_to_config, build_capabilities, resolve_params

    caps = build_capabilities(device="cpu")
    assert caps["cover_modes"] == ["overlay", "skip", "normal"]
    assert caps["param_schema"]["cover_mode"]["default"] == "overlay"

    p = Path(__file__).resolve().parents[1] / "manga_translator_lite" / "config.py"
    spec = importlib.util.spec_from_file_location("mtl_cfg_cover", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    base = mod.Config()
    assert base.inpainter.cover_mode.value == "overlay"

    resolved_skip = resolve_params(override_params={"cover_mode": "skip"})
    cfg_skip = apply_params_to_config(base, resolved_skip)
    assert cfg_skip.inpainter.cover_mode.value == "skip"

    resolved_norm = resolve_params(override_params={"cover_mode": "normal"})
    cfg_norm = apply_params_to_config(base, resolved_norm)
    assert cfg_norm.inpainter.cover_mode.value == "normal"

    with pytest.raises(ValueError, match="cover_mode"):
        resolve_params(override_params={"cover_mode": "invalid_mode"})


def test_auto_glossary_extraction_and_boundary_matching(tmp_path) -> None:
    """Auto-glossary parses fenced JSON, filters 1-char noise, preserves manual entries, and matches ASCII word boundaries."""
    from manga_translator_lite.pipeline.schema import Block, Page, Translation, Workspace, load_glossary
    from manga_translator_lite.pipeline.translate import (
        _ensure_glossary,
        _glossary_violations,
        _term_in_source,
    )
    from manga_translator_lite.translators.llm import parse_glossary_json

    parsed = parse_glossary_json(
        '```json\n{"アリス": {"target": "爱丽丝", "category": "character"}, '
        '"あ": {"target": "啊", "category": "term"}, '
        '"桜ヶ丘": {"target": "樱丘", "category": "place"}}\n```'
    )
    assert parsed == {
        "アリス": {"target": "爱丽丝", "category": "character"},
        "桜ヶ丘": {"target": "樱丘", "category": "place"},
    }

    assert _term_in_source("Al", "Hey Al, wait!") is True
    assert _term_in_source("Al", "Always wait!") is False
    assert _term_in_source("アリス", "アリスちゃん来て！") is True

    ws = Workspace(
        root=str(tmp_path),
        target_lang="CHS",
        task_name="t1",
        pages=[
            Page(
                index=0,
                name="01.png",
                size=(100, 100),
                original="01.png",
                clean="clean/01.png",
                blocks=[
                    Block(
                        id="p0000_b000",
                        text="アリスは桜ヶ丘に住んでいる",
                        bbox=[0, 0, 10, 10],
                        polygon=[[0, 0], [10, 0], [10, 10], [0, 10]],
                        lines=[],
                    )
                ],
            )
        ],
    )

    class _FakeExtractor:
        async def extract_glossary(self, script: str):
            return {
                "アリス": {"target": "爱丽丝", "category": "character"},
                "桜ヶ丘": {"target": "樱丘", "category": "place"},
                "存在しない": {"target": "不存在", "category": "term"},
            }

    g = asyncio.run(_ensure_glossary(ws, _FakeExtractor(), {}, "CHS", enabled=True))
    assert g["アリス"]["CHS"] == "爱丽丝"
    assert g["アリス"]["rule"] == "fixed"
    assert g["桜ヶ丘"]["CHS"] == "樱丘"
    assert "存在しない" not in g
    assert load_glossary(str(tmp_path))["アリス"]["CHS"] == "爱丽丝"

    # Violations catch drifted transliteration "阿丽丝"
    blocks_by_id = {"p0000_b000": ws.pages[0].blocks[0]}
    drifted = {"p0000_b000": Translation(text="阿丽丝住在樱丘")}
    violations = _glossary_violations(blocks_by_id, drifted, g, "CHS")
    assert len(violations) == 1
    assert violations[0][0] == "p0000_b000"
    assert "爱丽丝" in violations[0][3]


def test_retranslate_with_layout_json_does_not_fail_on_version_int(tmp_path):
    """Re-extracting / remapping a task that already has ``translations/CHS.layout.json``
    must not treat the layout file as a translation map (which used to fail with
    ``'int' object has no attribute 'get'`` on ``{"version": 1, "blocks": ...}``)."""
    from manga_translator_lite.pipeline.schema import (
        Block,
        Page,
        Translation,
        Workspace,
        load_layout_overrides,
        load_translations,
        save_layout_overrides,
        save_translations,
    )
    from manga_translator_lite.pipeline.extract import (
        _list_translation_langs,
        _merge_task_translations,
        _remap_translation_keys,
    )

    old_page = Page(
        index=0,
        name="0000.png",
        original="0000.png",
        size=(200, 200),
        clean="clean/0000.png",
        blocks=[
            Block(
                id="p0001_b000",
                text="こんにちは",
                bbox=[10, 10, 80, 40],
                polygon=[[10, 10], [90, 10], [90, 50], [10, 50]],
                lines=[],
            )
        ],
    )
    new_page = Page(
        index=0,
        name="0000.png",
        original="0000.png",
        size=(200, 200),
        clean="clean/0000.png",
        blocks=[
            Block(
                id="p0000_b000",
                text="こんにちは",
                bbox=[10, 10, 80, 40],
                polygon=[[10, 10], [90, 10], [90, 50], [10, 50]],
                lines=[],
            )
        ],
    )
    ws = Workspace(root=str(tmp_path), target_lang="CHS", task_name="t1", pages=[new_page])
    save_translations(str(tmp_path), "CHS", {"p0001_b000": Translation(text="你好", edited=True)})
    save_layout_overrides(str(tmp_path), "CHS", {"p0001_b000": {"bbox": [12, 14, 80, 40], "fixed_region": True}})

    # Also drop a hidden temp file to ensure dotfiles are ignored.
    (tmp_path / "translations" / ".CHS.json.tmp.123").write_text('{"version": 1}', encoding="utf-8")

    assert _list_translation_langs(str(tmp_path / "translations")) == ["CHS"]

    # 1. _remap_translation_keys (triggered on resume when block IDs normalize)
    _remap_translation_keys(ws, {"p0001_b000": "p0000_b000"})
    assert load_translations(str(tmp_path), "CHS")["p0000_b000"].text == "你好"
    assert load_layout_overrides(str(tmp_path), "CHS")["p0000_b000"]["bbox"] == [12, 14, 80, 40]
    assert not (tmp_path / "translations" / "CHS.layout.json.json").exists()

    # 2. _merge_task_translations (triggered on extract --overwrite / restart keep_edited=True)
    save_translations(str(tmp_path), "CHS", {"p0001_b000": Translation(text="你好", edited=True)})
    save_layout_overrides(str(tmp_path), "CHS", {"p0001_b000": {"bbox": [20, 22, 80, 40], "fixed_region": True}})
    _merge_task_translations(ws, {"0000.png": old_page})
    assert load_translations(str(tmp_path), "CHS")["p0000_b000"].text == "你好"
    assert load_layout_overrides(str(tmp_path), "CHS")["p0000_b000"]["bbox"] == [20, 22, 80, 40]
