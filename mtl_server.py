#!/usr/bin/env python3
"""Standalone runner for the MTL single-book translation service (MTL-01+).

Example:
    python mtl_server.py --data-dir ./mtl_data --host 0.0.0.0 --port 8765 --token my-secret
"""
from __future__ import annotations

import argparse
import os
import secrets
import sys
from pathlib import Path

from mtl_service import SERVICE_VERSION
from mtl_service.http_server import MTLServiceServer
from mtl_service.workspace import ManagedTaskStore


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the Manga Translator Lite single-book service (HTTP data plane + MCP)."
    )
    p.add_argument(
        "--data-dir",
        default=os.environ.get("MTL_DATA_DIR", "./mtl_data"),
        help="Managed workspace root directory (default: ./mtl_data or $MTL_DATA_DIR)",
    )
    p.add_argument(
        "--host",
        default=os.environ.get("MTL_HOST", "127.0.0.1"),
        help="Bind address (use 0.0.0.0 for LAN access; default: 127.0.0.1)",
    )
    p.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MTL_PORT", "8765")),
        help="Port to listen on (default: 8765)",
    )
    p.add_argument(
        "--token",
        default=os.environ.get("MTL_SERVER_TOKEN", ""),
        help="Bearer token for API/MCP auth (default: $MTL_SERVER_TOKEN, or auto-generated)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    token = (args.token or "").strip()
    generated = False
    if not token:
        token = secrets.token_hex(24)
        generated = True

    data_dir = Path(args.data_dir).resolve()
    store = ManagedTaskStore(data_dir)
    server = MTLServiceServer((args.host, args.port), store, auth_token=token)

    print(f"MTL Service v{SERVICE_VERSION} listening on http://{args.host}:{args.port}")
    print(f"Data directory: {data_dir}")
    if generated:
        print(f"Generated Bearer token (pass via --token or MTL_SERVER_TOKEN to persist): {token}")
    else:
        print("Bearer token: configured")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MTL Service...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
