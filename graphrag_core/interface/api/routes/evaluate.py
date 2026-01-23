"""Evaluate API routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from graphrag_core.domain.ports.inbound import EvaluateCommand
from graphrag_core.interface.api.schemas import EvaluateRequest, EvaluateResponse
from graphrag_core.interface.api.dependencies import get_container, Container

router = APIRouter(prefix="/evaluate", tags=["evaluate"])


@router.post("", response_model=EvaluateResponse)
async def evaluate_pipeline(
    request: EvaluateRequest,
    container: Container = Depends(get_container),
) -> EvaluateResponse:
    """Evaluate pipeline output quality."""
    if not container.state.chunks:
        raise HTTPException(
            status_code=400,
            detail="No data to evaluate. Run the pipeline first.",
        )

    command = EvaluateCommand(
        documents=container.state.documents,
        chunks=container.state.chunks,
        topics=container.state.topics,
        entities=container.state.entities,
        edges=container.state.edges,
        output_dir=Path(request.output_dir) if request.output_dir else None,
    )

    result = await container.evaluate_service.evaluate(command)

    return EvaluateResponse(
        overall_score=result.overall_score,
        summary=result.summary,
        retrieval_checks=result.retrieval_checks,
        topic_diversity=result.topic_diversity,
        graph_checks=result.graph_checks,
        entity_coverage=result.entity_coverage,
        warnings=result.warnings,
        report_path=str(result.report_path) if result.report_path else None,
    )
