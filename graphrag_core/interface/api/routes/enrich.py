"""Enrich API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from graphrag_core.domain.ports.inbound import EnrichCommand
from graphrag_core.interface.api.schemas import EnrichRequest, EnrichResponse
from graphrag_core.interface.api.dependencies import get_container, Container

router = APIRouter(prefix="/enrich", tags=["enrich"])


@router.post("", response_model=EnrichResponse)
async def enrich_data(
    request: EnrichRequest,
    container: Container = Depends(get_container),
) -> EnrichResponse:
    """Enrich data with entities and graph edges."""
    if not container.state.chunks:
        raise HTTPException(
            status_code=400,
            detail="No chunks to enrich. Process documents first.",
        )

    command = EnrichCommand(
        documents=container.state.documents,
        chunks=container.state.chunks,
        topics=container.state.topics,
        entity_extractor=request.entity_extractor,
        build_edges=request.build_edges,
        topk_similarity=request.topk_similarity,
    )

    result = await container.enrich_service.enrich(command)

    # Update state
    container.state.entities = result.entities
    container.state.edges = result.edges

    return EnrichResponse(
        entity_count=len(result.entities),
        edge_count=len(result.edges),
        errors=result.errors,
    )
