"""API request schemas."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class IngestFilesRequest(BaseModel):
    """Request for ingesting files."""

    paths: List[str] = Field(..., description="List of file paths to ingest")
    no_ocr: bool = Field(default=False, description="Skip OCR for images")
    no_asr: bool = Field(default=False, description="Skip ASR for audio")


class IngestUrlsRequest(BaseModel):
    """Request for ingesting URLs."""

    urls: Optional[List[str]] = Field(default=None, description="List of URLs to ingest")
    urls_file: Optional[str] = Field(default=None, description="Path to file containing URLs")
    seed_url: Optional[str] = Field(default=None, description="Seed URL for crawling")
    crawl: bool = Field(default=False, description="Enable web crawling")
    max_depth: int = Field(default=2, description="Maximum crawl depth")
    max_pages: int = Field(default=50, description="Maximum pages to crawl")
    same_domain_only: bool = Field(default=True, description="Only crawl same domain")
    respect_robots: bool = Field(default=True, description="Respect robots.txt")
    include_pattern: Optional[str] = Field(default=None, description="URL include pattern")
    exclude_pattern: Optional[str] = Field(default=None, description="URL exclude pattern")


class ProcessRequest(BaseModel):
    """Request for processing documents."""

    chunk_size: int = Field(default=1000, description="Target chunk size")
    chunk_overlap: float = Field(default=0.1, description="Chunk overlap fraction")
    embedder_type: str = Field(default="local", description="Embedder type")
    embedder_model: str = Field(default="all-MiniLM-L6-v2", description="Embedder model")
    topic_method: str = Field(default="cluster", description="Topic identification method")
    num_topics: Optional[int] = Field(default=None, description="Number of topics")
    mode: Optional[str] = Field(default=None, description="Preset mode: strict|balanced|permissive")
    remove_boilerplate: Optional[bool] = Field(
        default=None, description="Override boilerplate removal"
    )
    drop_short_blocks: Optional[bool] = Field(
        default=None, description="Drop short nav-like blocks"
    )
    entity_types: Optional[List[str]] = Field(default=None, description="Allowed entity labels")
    allow_digits: Optional[bool] = Field(default=None, description="Allow digits in entities")
    allow_lower_single: Optional[bool] = Field(
        default=None, description="Allow lowercase single-token entities"
    )
    edge_similarity_threshold: Optional[float] = Field(
        default=None, description="Edge similarity threshold"
    )


class EnrichRequest(BaseModel):
    """Request for enriching data."""

    entity_extractor: str = Field(default="local", description="Entity extractor type")
    build_edges: bool = Field(default=True, description="Build semantic edges")
    topk_similarity: int = Field(default=3, description="Top-k similar entities for edges")


class ExportRequest(BaseModel):
    """Request for exporting data."""

    output_dir: str = Field(..., description="Output directory path")
    format: str = Field(default="jsonl", description="Export format (jsonl or parquet)")


class EvaluateRequest(BaseModel):
    """Request for evaluating pipeline output."""

    output_dir: Optional[str] = Field(default=None, description="Output directory for report")


class PipelineRequest(BaseModel):
    """Request for running full pipeline."""

    # Ingest options
    paths: Optional[List[str]] = Field(default=None, description="File paths to ingest")
    urls: Optional[List[str]] = Field(default=None, description="URLs to ingest")
    seed_url: Optional[str] = Field(default=None, description="Seed URL for crawling")
    crawl: bool = Field(default=False, description="Enable web crawling")
    no_ocr: bool = Field(default=False, description="Skip OCR")
    no_asr: bool = Field(default=False, description="Skip ASR")

    # Process options
    chunk_size: int = Field(default=1000, description="Target chunk size")
    chunk_overlap: float = Field(default=0.1, description="Chunk overlap fraction")
    embedder_model: str = Field(default="all-MiniLM-L6-v2", description="Embedder model")
    num_topics: Optional[int] = Field(default=None, description="Number of topics")
    mode: Optional[str] = Field(default=None, description="Preset mode: strict|balanced|permissive")
    remove_boilerplate: Optional[bool] = Field(
        default=None, description="Override boilerplate removal"
    )
    drop_short_blocks: Optional[bool] = Field(
        default=None, description="Drop short nav-like blocks"
    )
    entity_types: Optional[List[str]] = Field(default=None, description="Allowed entity labels")
    allow_digits: Optional[bool] = Field(default=None, description="Allow digits in entities")
    allow_lower_single: Optional[bool] = Field(
        default=None, description="Allow lowercase single-token entities"
    )
    edge_similarity_threshold: Optional[float] = Field(
        default=None, description="Edge similarity threshold"
    )

    # Enrich options
    extract_entities: bool = Field(default=True, description="Extract entities")
    build_edges: bool = Field(default=True, description="Build semantic edges")

    # Export options
    output_dir: str = Field(..., description="Output directory path")
    export_format: str = Field(default="jsonl", description="Export format")


class QARequest(BaseModel):
    """Request for question answering."""

    query: str = Field(..., description="Question to answer")
    top_k: int = Field(default=5, description="Number of results to return")
    use_reranker: bool = Field(default=True, description="Use cross-encoder reranker")
