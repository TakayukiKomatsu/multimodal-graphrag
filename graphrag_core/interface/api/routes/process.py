"""Process API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from graphrag_core.domain.ports.inbound import ProcessCommand
from graphrag_core.interface.api.schemas import ProcessRequest, ProcessResponse
from graphrag_core.interface.api.dependencies import get_container, Container

router = APIRouter(prefix="/process", tags=["process"])


@router.post("", response_model=ProcessResponse)
async def process_documents(
    request: ProcessRequest,
    container: Container = Depends(get_container),
) -> ProcessResponse:
    """Process ingested documents: clean, chunk, embed, identify topics."""
    if not container.state.documents:
        raise HTTPException(
            status_code=400,
            detail="No documents to process. Ingest documents first.",
        )

    command = ProcessCommand(
        documents=container.state.documents,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
        embedder_type=request.embedder_type,
        embedder_model=request.embedder_model,
        topic_method=request.topic_method,
        num_topics=request.num_topics,
    )

    result = await container.process_service.process(command)

    # Update state
    container.state.documents = result.documents
    container.state.chunks = result.chunks
    container.state.topics = result.topics

    return ProcessResponse(
        document_count=len(result.documents),
        chunk_count=len(result.chunks),
        topic_count=len(result.topics),
        errors=result.errors,
    )
