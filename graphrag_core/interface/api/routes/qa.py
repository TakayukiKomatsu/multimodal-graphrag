"""QA API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from graphrag_core.domain.ports.inbound import QACommand
from graphrag_core.interface.api.schemas import QARequest, QAResponse
from graphrag_core.interface.api.dependencies import get_container, Container

router = APIRouter(prefix="/qa", tags=["qa"])


@router.post("", response_model=QAResponse)
async def query(
    request: QARequest,
    container: Container = Depends(get_container),
) -> QAResponse:
    """Answer a question using indexed chunks with optional reranking."""
    if not container.state.chunks:
        raise HTTPException(
            status_code=400,
            detail="No chunks available. Run the pipeline first.",
        )

    command = QACommand(
        query=request.query,
        chunks=container.state.chunks,
        top_k=request.top_k,
        use_reranker=request.use_reranker,
    )

    result = await container.qa_service.answer(command)

    return QAResponse(
        query=result.query,
        results=result.results,
        total_candidates=result.total_candidates,
    )
