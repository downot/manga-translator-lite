"""Standalone single-book translation service for Manga Translator Lite.

Intentionally lives at the repo root (outside ``manga_translator_lite/``) so
importing the service, workspace store, or HTTP/MCP handlers never pulls heavy
ML dependencies (PyTorch, OpenCV, etc.) until a pipeline job actually runs.
"""
from __future__ import annotations

SERVICE_VERSION = "0.1.0"
