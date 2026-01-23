"""Pipeline API routes for running full pipeline."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from graphrag_core.domain.ports.inbound import (
    IngestFilesCommand,
    IngestUrlsCommand,
    ProcessCommand,
    EnrichCommand,
    ExportCommand,
    EvaluateCommand,
)
from graphrag_core.interface.api.schemas import (
    PipelineRequest,
    PipelineResponse,
    EvaluateResponse,
)
from graphrag_core.interface.api.dependencies import (
    get_container,
    Container,
    build_container_with_mode,
)

router = APIRouter(prefix="/pipeline", tags=["pipeline"])


@router.post("/run", response_model=PipelineResponse)
async def run_pipeline(
    request: PipelineRequest,
    container: Container = Depends(get_container),
) -> PipelineResponse:
    """Run the full GraphRAG pipeline."""
    errors: list[str] = []

    # Build a fresh container with mode/overrides per request
    container = build_container_with_mode(
        mode=request.mode,
        remove_boilerplate=request.remove_boilerplate,
        drop_short_blocks=request.drop_short_blocks,
        entity_types=request.entity_types,
        allow_digits=request.allow_digits,
        allow_lower_single=request.allow_lower_single,
        edge_similarity_threshold=request.edge_similarity_threshold,
        embedder_model=request.embedder_model,
    )
    container.state.clear()

    # Step 1: Ingest
    if request.paths:
        ingest_files_cmd = IngestFilesCommand(
            paths=[Path(p) for p in request.paths],
            no_ocr=request.no_ocr,
            no_asr=request.no_asr,
        )
        ingest_result = await container.ingest_service.ingest_files(ingest_files_cmd)
        container.state.documents.extend(ingest_result.documents)
        errors.extend(ingest_result.errors)

    if request.urls or request.seed_url:
        ingest_urls_cmd = IngestUrlsCommand(
            urls=request.urls,
            seed_url=request.seed_url,
            crawl=request.crawl,
        )
        ingest_result = await container.ingest_service.ingest_urls(ingest_urls_cmd)
        container.state.documents.extend(ingest_result.documents)
        errors.extend(ingest_result.errors)

    if not container.state.documents:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested. Provide paths or URLs.",
        )

    # Step 2: Process
    process_cmd = ProcessCommand(
        documents=container.state.documents,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
        embedder_model=request.embedder_model,
        num_topics=request.num_topics,
    )
    process_result = await container.process_service.process(process_cmd)
    container.state.documents = process_result.documents
    container.state.chunks = process_result.chunks
    container.state.topics = process_result.topics
    errors.extend(process_result.errors)

    # Step 3: Enrich (optional)
    if request.extract_entities:
        enrich_cmd = EnrichCommand(
            documents=container.state.documents,
            chunks=container.state.chunks,
            topics=container.state.topics,
            build_edges=request.build_edges,
        )
        enrich_result = await container.enrich_service.enrich(enrich_cmd)
        container.state.entities = enrich_result.entities
        container.state.edges = enrich_result.edges
        errors.extend(enrich_result.errors)

    # Step 4: Export
    export_cmd = ExportCommand(
        output_dir=Path(request.output_dir),
        documents=container.state.documents,
        chunks=container.state.chunks,
        topics=container.state.topics,
        entities=container.state.entities,
        edges=container.state.edges,
        format=request.export_format,
    )
    export_result = await container.export_service.export(export_cmd)
    errors.extend(export_result.errors)

    # Step 5: Evaluate
    evaluate_cmd = EvaluateCommand(
        documents=container.state.documents,
        chunks=container.state.chunks,
        topics=container.state.topics,
        entities=container.state.entities,
        edges=container.state.edges,
        output_dir=Path(request.output_dir),
    )
    evaluate_result = await container.evaluate_service.evaluate(evaluate_cmd)

    return PipelineResponse(
        document_count=len(container.state.documents),
        chunk_count=len(container.state.chunks),
        topic_count=len(container.state.topics),
        entity_count=len(container.state.entities),
        edge_count=len(container.state.edges),
        output_dir=str(export_result.output_dir),
        files={k: str(v) for k, v in export_result.files.items()},
        evaluation=EvaluateResponse(
            overall_score=evaluate_result.overall_score,
            summary=evaluate_result.summary,
            retrieval_checks=evaluate_result.retrieval_checks,
            topic_diversity=evaluate_result.topic_diversity,
            graph_checks=evaluate_result.graph_checks,
            entity_coverage=evaluate_result.entity_coverage,
            warnings=evaluate_result.warnings,
            report_path=str(evaluate_result.report_path) if evaluate_result.report_path else None,
        ),
        errors=errors,
    )


@router.post("/clear")
async def clear_pipeline(
    container: Container = Depends(get_container),
) -> dict[str, str]:
    """Clear pipeline state."""
    container.state.clear()
    return {"status": "cleared"}
