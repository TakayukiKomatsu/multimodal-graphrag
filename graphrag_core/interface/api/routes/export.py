"""Export API routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from graphrag_core.domain.ports.inbound import ExportCommand
from graphrag_core.interface.api.schemas import ExportRequest, ExportResponse
from graphrag_core.interface.api.dependencies import get_container, Container

router = APIRouter(prefix="/export", tags=["export"])


@router.post("", response_model=ExportResponse)
async def export_data(
    request: ExportRequest,
    container: Container = Depends(get_container),
) -> ExportResponse:
    """Export graph data to files."""
    if not container.state.documents and not container.state.chunks:
        raise HTTPException(
            status_code=400,
            detail="No data to export. Run the pipeline first.",
        )

    command = ExportCommand(
        output_dir=Path(request.output_dir),
        documents=container.state.documents,
        chunks=container.state.chunks,
        topics=container.state.topics,
        entities=container.state.entities,
        edges=container.state.edges,
        format=request.format,
    )

    result = await container.export_service.export(command)

    return ExportResponse(
        output_dir=str(result.output_dir),
        files={k: str(v) for k, v in result.files.items()},
        errors=result.errors,
    )
