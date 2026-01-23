"""API routes."""

from __future__ import annotations

from .ingest import router as ingest_router
from .process import router as process_router
from .enrich import router as enrich_router
from .export import router as export_router
from .evaluate import router as evaluate_router
from .pipeline import router as pipeline_router
from .health import router as health_router
from .qa import router as qa_router

__all__ = [
    "ingest_router",
    "process_router",
    "enrich_router",
    "export_router",
    "evaluate_router",
    "pipeline_router",
    "health_router",
    "qa_router",
]
