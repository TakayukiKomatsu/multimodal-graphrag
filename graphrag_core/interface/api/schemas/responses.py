"""API response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DocumentResponse(BaseModel):
    """Response for a document."""

    id: str
    source_path: str
    modality: str
    raw_text_length: int
    cleaned_text_length: int
    created_at: datetime


class ChunkResponse(BaseModel):
    """Response for a chunk."""

    id: str
    document_id: str
    text_preview: str
    text_length: int
    has_embedding: bool
    topic_id: Optional[str]


class TopicResponse(BaseModel):
    """Response for a topic."""

    id: str
    label: str
    keywords: List[str]
    description: Optional[str]
    chunk_count: int


class EntityResponse(BaseModel):
    """Response for an entity."""

    id: str
    name: str
    entity_type: str
    description: Optional[str]
    chunk_count: int


class EdgeResponse(BaseModel):
    """Response for a graph edge."""

    id: str
    source_id: str
    target_id: str
    edge_type: str
    weight: float


class IngestResponse(BaseModel):
    """Response for ingestion."""

    documents: List[DocumentResponse]
    document_count: int
    errors: List[str]


class ProcessResponse(BaseModel):
    """Response for processing."""

    document_count: int
    chunk_count: int
    topic_count: int
    errors: List[str]


class EnrichResponse(BaseModel):
    """Response for enrichment."""

    entity_count: int
    edge_count: int
    errors: List[str]


class ExportResponse(BaseModel):
    """Response for export."""

    output_dir: str
    files: Dict[str, str]
    errors: List[str]


class EvaluateResponse(BaseModel):
    """Response for evaluation."""

    overall_score: float
    summary: Dict[str, Any]
    retrieval_checks: Dict[str, Any]
    topic_diversity: Dict[str, Any]
    graph_checks: Dict[str, Any]
    entity_coverage: Dict[str, Any]
    warnings: List[str]
    report_path: Optional[str]


class PipelineResponse(BaseModel):
    """Response for full pipeline execution."""

    document_count: int
    chunk_count: int
    topic_count: int
    entity_count: int
    edge_count: int
    output_dir: str
    files: Dict[str, str]
    evaluation: Optional[EvaluateResponse]
    errors: List[str]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    timestamp: datetime


class StatsResponse(BaseModel):
    """Response for current pipeline stats."""

    document_count: int
    chunk_count: int
    topic_count: int
    entity_count: int
    edge_count: int


class QAResponse(BaseModel):
    """Response for question answering."""

    query: str
    results: List[Dict[str, Any]]
    total_candidates: int
