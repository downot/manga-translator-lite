"""Unit and HTTP integration tests for MTL-01 (managed workspace, data plane, auth)."""
from __future__ import annotations

import hashlib
import io
import json
import stat
import urllib.parse
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

import mtl_server
from mtl_service import SERVICE_VERSION
from mtl_service.workspace import (
    InvalidCBZError,
    ManagedTaskStore,
    PayloadTooLargeError,
    TaskNotFoundError,
)


def _make_cbz_bytes(entries: List[Tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


def _make_sample_cbz() -> bytes:
    # Deliberately out of natural order plus non-image metadata and macOS junk
    return _make_cbz_bytes(
        [
            ("ComicInfo.xml", b"<ComicInfo><Title>Demo</Title></ComicInfo>"),
            ("__MACOSX/._page_1.png", b"junk"),
            ("chapter1/page_10.png", b"\x89PNG-page-10"),
            ("chapter1/page_2.jpg", b"\xff\xd8-page-2"),
            ("chapter1/page_1.png", b"\x89PNG-page-1"),
        ]
    )


def _make_symlink_cbz() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zi = zipfile.ZipInfo("0001.png")
        zi.create_system = 3  # Unix
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# ManagedTaskStore tests
# ---------------------------------------------------------------------------


def test_workspace_creates_managed_task_in_natural_order(tmp_path: Path) -> None:
    store = ManagedTaskStore(tmp_path / "mtl_data")
    raw_cbz = _make_sample_cbz()

    meta = store.create_task_from_stream(
        io.BytesIO(raw_cbz),
        filename="My Manga Vol 1.cbz",
        content_length=len(raw_cbz),
    )

    assert meta["title"] == "My Manga Vol 1"
    assert meta["original_filename"] == "My Manga Vol 1.cbz"
    assert meta["page_count"] == 3
    assert meta["source_bytes"] == len(raw_cbz)
    assert meta["source_sha256"] == hashlib.sha256(raw_cbz).hexdigest()
    assert len(meta["editor_token"]) == 32

    # Verify natural sort order: page_1 -> page_2 -> page_10
    assert [p["archive_name"] for p in meta["pages"]] == [
        "chapter1/page_1.png",
        "chapter1/page_2.jpg",
        "chapter1/page_10.png",
    ]
    assert [p["raw_name"] for p in meta["pages"]] == [
        "0000.png",
        "0001.jpg",
        "0002.png",
    ]

    tdir = store.task_dir(meta["task_id"])
    assert (tdir / "source.cbz").read_bytes() == raw_cbz
    assert (tdir / "raw" / "0000.png").read_bytes() == b"\x89PNG-page-1"
    assert (tdir / "raw" / "0001.jpg").read_bytes() == b"\xff\xd8-page-2"
    assert (tdir / "raw" / "0002.png").read_bytes() == b"\x89PNG-page-10"
    assert (tdir / "clean").is_dir()
    assert (tdir / "translations").is_dir()
    assert (tdir / "exports").is_dir()


def test_workspace_rejects_bad_cbz_and_leaves_no_staging(tmp_path: Path) -> None:
    store = ManagedTaskStore(tmp_path / "mtl_data")

    with pytest.raises(InvalidCBZError):
        store.create_task_from_stream(io.BytesIO(b"not a zip file"), filename="bad.cbz")

    with pytest.raises(InvalidCBZError):
        store.create_task_from_stream(
            io.BytesIO(_make_cbz_bytes([("notes.txt", b"hello")])),
            filename="no_images.cbz",
        )

    with pytest.raises(InvalidCBZError):
        store.create_task_from_stream(
            io.BytesIO(_make_cbz_bytes([("../escape.png", b"evil")])),
            filename="slip.cbz",
        )

    with pytest.raises(InvalidCBZError):
        store.create_task_from_stream(
            io.BytesIO(_make_symlink_cbz()),
            filename="symlink.cbz",
        )

    # Ensure no leftover .staging-* directories remain
    leftovers = list((tmp_path / "mtl_data" / "tasks").iterdir())
    assert leftovers == []


def test_workspace_enforces_upload_limit_and_cleans_stale_staging(tmp_path: Path) -> None:
    data_dir = tmp_path / "mtl_data"
    stale = data_dir / "tasks" / ".staging-orphan"
    stale.mkdir(parents=True)
    (stale / "partial").write_bytes(b"123")

    store = ManagedTaskStore(data_dir, max_upload_bytes=64)
    assert not stale.exists()

    cbz = _make_sample_cbz()
    assert len(cbz) > 64
    with pytest.raises(PayloadTooLargeError):
        store.create_task_from_stream(io.BytesIO(cbz), content_length=len(cbz))
    assert store.count_tasks() == 0


def test_workspace_export_save_and_delete(tmp_path: Path) -> None:
    store = ManagedTaskStore(tmp_path / "mtl_data")
    meta = store.create_task_from_stream(io.BytesIO(_make_sample_cbz()))
    task_id = meta["task_id"]

    assert store.get_export_cbz(task_id, "CHS") is None

    rendered_cbz = tmp_path / "rendered.cbz"
    rendered_bytes = _make_cbz_bytes([("0000.png", b"translated-img")])
    rendered_cbz.write_bytes(rendered_bytes)

    saved = store.save_export_cbz(task_id, "CHS", rendered_cbz)
    assert saved["bytes"] == len(rendered_bytes)
    assert saved["sha256"] == hashlib.sha256(rendered_bytes).hexdigest()

    got = store.get_export_cbz(task_id, "CHS")
    assert got is not None
    path, size, sha256 = got
    assert path.read_bytes() == rendered_bytes
    assert size == len(rendered_bytes)
    assert sha256 == saved["sha256"]

    with pytest.raises(ValueError):
        store.get_export_cbz(task_id, "../evil")

    freed = store.delete_task(task_id)
    assert freed > 0
    with pytest.raises(TaskNotFoundError):
        store.get_task(task_id)


# ---------------------------------------------------------------------------
# HTTP Server integration tests (in-process HTTP/1.1 framing, sandbox-safe)
# ---------------------------------------------------------------------------


class _FakeSocket:
    """Minimal socket adapter so BaseHTTPRequestHandler runs real HTTP/1.1 framing in-memory."""

    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self._out = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        if "r" in mode:
            return self._in
        return self._out

    def sendall(self, data: bytes) -> None:
        self._out.write(data)

    def close(self) -> None:
        pass

    def response_bytes(self) -> bytes:
        return self._out.getvalue()


class _FakeResponseSocket:
    def __init__(self, raw_response: bytes) -> None:
        self._buf = io.BytesIO(raw_response)

    def makefile(self, mode: str, *args, **kwargs):
        return self._buf


class _InProcessServer:
    """Lightweight stand-in carrying the exact attributes MTLServiceServer exposes."""

    def __init__(self, store: ManagedTaskStore, auth_token: str) -> None:
        self.store = store
        self.auth_token = auth_token
        self.device_probe = lambda: "mps"
        self.active_jobs_probe = lambda: 0


@pytest.fixture()
def mtl_http_server(tmp_path: Path):
    store = ManagedTaskStore(tmp_path / "mtl_data", max_upload_bytes=10 * 1024 * 1024)
    token = "test-secret-token-123"
    srv = _InProcessServer(store, auth_token=token)
    return srv, token, store


def _request(
    srv: _InProcessServer,
    path: str,
    *,
    method: str = "GET",
    token: Optional[str] = None,
    data: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    import http.client
    from mtl_service.http_server import MTLRequestHandler

    hdrs = dict(headers or {})
    if token is not None:
        hdrs["Authorization"] = f"Bearer {token}"
    body = data or b""
    if data is not None and "Content-Length" not in hdrs:
        hdrs["Content-Length"] = str(len(body))
    hdrs.setdefault("Host", "127.0.0.1:8765")
    hdrs.setdefault("Connection", "close")

    lines = [f"{method} {path} HTTP/1.1"]
    for k, v in hdrs.items():
        lines.append(f"{k}: {v}")
    raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body

    sock = _FakeSocket(raw_req)
    MTLRequestHandler(sock, ("127.0.0.1", 0), srv)  # type: ignore[arg-type]

    resp = http.client.HTTPResponse(_FakeResponseSocket(sock.response_bytes()))
    resp.begin()
    resp_body = resp.read()
    resp_headers = dict(resp.getheaders())
    return resp.status, resp_headers, resp_body


def test_http_health_and_auth_enforcement(mtl_http_server) -> None:
    srv, token, _ = mtl_http_server

    status, _, body = _request(srv, "/health")
    assert status == 200
    payload = json.loads(body)
    assert payload["status"] == "ok"
    assert payload["version"] == SERVICE_VERSION
    assert payload["device"] == "mps"
    assert payload["task_count"] == 0

    # Unauthenticated and wrong-token requests must be rejected with 401
    for bad_token in (None, "", "wrong-token"):
        st, _, _ = _request(srv, "/api/tasks", token=bad_token)
        assert st == 401
        st, _, _ = _request(
            srv,
            "/api/tasks/upload",
            method="POST",
            token=bad_token,
            data=b"abc",
            headers={"Content-Type": "application/octet-stream"},
        )
        assert st == 401

    st, _, body = _request(srv, "/api/tasks", token=token)
    assert st == 200
    assert json.loads(body) == {"tasks": [], "total": 0}


def test_http_octet_stream_upload_list_export_download_and_delete(
    mtl_http_server, tmp_path: Path
) -> None:
    srv, token, store = mtl_http_server
    cbz = _make_sample_cbz()

    # Upload via application/octet-stream with URL-encoded Unicode filename & title
    encoded_name = urllib.parse.quote("测试漫画 Vol.1.cbz")
    encoded_title = urllib.parse.quote("测试漫画 第一卷")
    st, _, body = _request(
        srv,
        "/api/tasks/upload",
        method="POST",
        token=token,
        data=cbz,
        headers={
            "Content-Type": "application/octet-stream",
            "X-Filename": encoded_name,
            "X-Title": encoded_title,
        },
    )
    assert st == 201
    created = json.loads(body)
    task_id = created["task_id"]
    assert created["title"] == "测试漫画 第一卷"
    assert created["original_filename"] == "测试漫画 Vol.1.cbz"
    assert created["page_count"] == 3
    assert created["source_sha256"] == hashlib.sha256(cbz).hexdigest()

    # List & Get
    st, _, body = _request(srv, "/api/tasks", token=token)
    assert st == 200
    listed = json.loads(body)
    assert listed["total"] == 1
    assert listed["tasks"][0]["task_id"] == task_id

    st, _, body = _request(srv, f"/api/tasks/{task_id}", token=token)
    assert st == 200
    detail = json.loads(body)
    assert detail["disk_bytes"] >= len(cbz)

    # Export before render -> 404
    st, _, _ = _request(srv, f"/api/tasks/{task_id}/exports/CHS.cbz", token=token)
    assert st == 404

    # Simulate rendered export CBZ and verify streaming download + SHA-256 header
    exported_bytes = _make_cbz_bytes([("0000.png", b"chs-page-0"), ("0001.png", b"chs-page-1")])
    tmp_export = tmp_path / "chs_out.cbz"
    tmp_export.write_bytes(exported_bytes)
    store.save_export_cbz(task_id, "CHS", tmp_export)

    st, hdrs, dl_body = _request(
        srv, f"/api/tasks/{task_id}/exports/CHS.cbz", token=token
    )
    assert st == 200
    assert dl_body == exported_bytes
    assert int(hdrs["Content-Length"]) == len(exported_bytes)
    assert hdrs["X-Content-SHA256"] == hashlib.sha256(exported_bytes).hexdigest()

    # Delete task
    st, _, body = _request(
        srv, f"/api/tasks/{task_id}", method="DELETE", token=token
    )
    assert st == 200
    assert json.loads(body)["deleted"] is True

    st, _, _ = _request(srv, f"/api/tasks/{task_id}", token=token)
    assert st == 404


def test_http_multipart_upload_and_error_codes(mtl_http_server) -> None:
    srv, token, _ = mtl_http_server
    # Include embedded CRLF sequences inside binary zip member to verify streaming multipart integrity
    cbz = _make_cbz_bytes(
        [
            ("01.png", b"\x89PNG\r\n\x1a\nline1\r\nline2\nend"),
            ("02.jpg", b"\xff\xd8\xff\r\njpeg-data\r\n"),
        ]
    )
    boundary = "----MTLTestBoundary7MA4YWxkTrZu0gW"

    mp_body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="title"\r\n\r\n'
        f"Multipart Demo\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="demo.cbz"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + cbz + f"\r\n--{boundary}--\r\n".encode("utf-8")

    st, _, body = _request(
        srv,
        "/api/tasks/upload",
        method="POST",
        token=token,
        data=mp_body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert st == 201
    created = json.loads(body)
    assert created["title"] == "Multipart Demo"
    assert created["page_count"] == 2
    assert created["source_sha256"] == hashlib.sha256(cbz).hexdigest()

    # Corrupt CBZ -> 400
    st, _, body = _request(
        srv,
        "/api/tasks/upload",
        method="POST",
        token=token,
        data=b"not-a-zip",
        headers={"Content-Type": "application/octet-stream"},
    )
    assert st == 400
    assert json.loads(body)["error"] == "invalid_cbz"

    # Missing Content-Length -> 411
    st, _, body = _request(
        srv,
        "/api/tasks/upload",
        method="POST",
        token=token,
        data=None,
        headers={"Content-Type": "application/octet-stream"},
    )
    assert st == 411
    assert json.loads(body)["error"] == "length_required"


def test_mtl_server_cli_parser_defaults_and_overrides() -> None:
    args = mtl_server.build_parser().parse_args(
        ["--data-dir", "/tmp/x", "--host", "0.0.0.0", "--port", "9000", "--token", "abc"]
    )
    assert args.data_dir == "/tmp/x"
    assert args.host == "0.0.0.0"
    assert args.port == 9000
    assert args.token == "abc"
