"""Backend package for the Armored Warfare Vehicle Extractor Web UI & REST API."""

from __future__ import annotations

from typing import Any

from .catalog_service import CatalogService
from .job_manager import JobManager
from .routes_preview import PreviewService

__all__ = [
    "CatalogService",
    "JobManager",
    "PreviewService",
    "run_server",
]


def run_server(*args: Any, **kwargs: Any) -> None:
    """Lazy wrapper around backend.app.run_server."""
    from .app import run_server as _run_server

    _run_server(*args, **kwargs)
