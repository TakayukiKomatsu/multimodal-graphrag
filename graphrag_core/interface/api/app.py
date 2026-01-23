"""FastAPI application."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from graphrag_core.interface.api.routes import (
    ingest_router,
    process_router,
    enrich_router,
    export_router,
    evaluate_router,
    pipeline_router,
    health_router,
    qa_router,
)


def create_app() -> FastAPI:
    """Create FastAPI application instance."""
    app = FastAPI(
        title="GraphRAG Core API",
        description="API for multimodal GraphRAG data ingestion pipeline",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(health_router)
    app.include_router(ingest_router)
    app.include_router(process_router)
    app.include_router(enrich_router)
    app.include_router(export_router)
    app.include_router(evaluate_router)
    app.include_router(pipeline_router)
    app.include_router(qa_router)

    return app


# Create default app instance
app = create_app()
