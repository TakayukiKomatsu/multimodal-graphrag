"""Health and stats API routes."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends

from graphrag_core.interface.api.schemas import HealthResponse, StatsResponse
from graphrag_core.interface.api.dependencies import get_container, Container

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        timestamp=datetime.now(),
    )


@router.get("/stats", response_model=StatsResponse)
async def get_stats(
    container: Container = Depends(get_container),
) -> StatsResponse:
    """Get current pipeline statistics."""
    return StatsResponse(
        document_count=len(container.state.documents),
        chunk_count=len(container.state.chunks),
        topic_count=len(container.state.topics),
        entity_count=len(container.state.entities),
        edge_count=len(container.state.edges),
    )
