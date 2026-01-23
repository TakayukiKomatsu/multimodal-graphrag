"""Ingest API routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from graphrag_core.domain.ports.inbound import IngestFilesCommand, IngestUrlsCommand
from graphrag_core.interface.api.schemas import (
    IngestFilesRequest,
    IngestUrlsRequest,
    IngestResponse,
    DocumentResponse,
)
from graphrag_core.interface.api.dependencies import get_container, Container

router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("/files", response_model=IngestResponse)
async def ingest_files(
    request: IngestFilesRequest,
    container: Container = Depends(get_container),
) -> IngestResponse:
    """Ingest documents from file paths."""
    command = IngestFilesCommand(
        paths=[Path(p) for p in request.paths],
        no_ocr=request.no_ocr,
        no_asr=request.no_asr,
    )

    result = await container.ingest_service.ingest_files(command)

    # Update state
    container.state.documents.extend(result.documents)

    return IngestResponse(
        documents=[
            DocumentResponse(
                id=str(doc.id),
                source_path=doc.source_path,
                modality=doc.modality.value,
                raw_text_length=len(doc.raw_text),
                cleaned_text_length=len(doc.cleaned_text),
                created_at=doc.created_at,
            )
            for doc in result.documents
        ],
        document_count=len(result.documents),
        errors=result.errors,
    )


@router.post("/urls", response_model=IngestResponse)
async def ingest_urls(
    request: IngestUrlsRequest,
    container: Container = Depends(get_container),
) -> IngestResponse:
    """Ingest documents from URLs."""
    command = IngestUrlsCommand(
        urls=request.urls,
        urls_file=Path(request.urls_file) if request.urls_file else None,
        seed_url=request.seed_url,
        crawl=request.crawl,
        max_depth=request.max_depth,
        max_pages=request.max_pages,
        same_domain_only=request.same_domain_only,
        respect_robots=request.respect_robots,
        include_pattern=request.include_pattern,
        exclude_pattern=request.exclude_pattern,
    )

    result = await container.ingest_service.ingest_urls(command)

    # Update state
    container.state.documents.extend(result.documents)

    return IngestResponse(
        documents=[
            DocumentResponse(
                id=str(doc.id),
                source_path=doc.source_path,
                modality=doc.modality.value,
                raw_text_length=len(doc.raw_text),
                cleaned_text_length=len(doc.cleaned_text),
                created_at=doc.created_at,
            )
            for doc in result.documents
        ],
        document_count=len(result.documents),
        errors=result.errors,
    )
