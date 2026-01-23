"""Outbound ports - interfaces for external services and repositories."""

from __future__ import annotations

from .repositories import (
    DocumentRepository,
    ChunkRepository,
    EntityRepository,
    TopicRepository,
    EdgeRepository,
)
from .cache_port import CachePort
from .ingestor_port import (
    IngestorPort,
    TextIngestorPort,
    PdfIngestorPort,
    ImageIngestorPort,
    AudioIngestorPort,
    WebIngestorPort,
    CrawlerPort,
)
from .processing_ports import (
    TextCleanerPort,
    ChunkerPort,
    EmbedderPort,
    TopicIdentifierPort,
    EntityExtractorPort,
    RerankerPort,
)
from .export_port import (
    GraphExporterPort,
    EdgeBuilderPort,
)

__all__ = [
    # Repositories
    "DocumentRepository",
    "ChunkRepository",
    "EntityRepository",
    "TopicRepository",
    "EdgeRepository",
    # Cache
    "CachePort",
    # Ingestors
    "IngestorPort",
    "TextIngestorPort",
    "PdfIngestorPort",
    "ImageIngestorPort",
    "AudioIngestorPort",
    "WebIngestorPort",
    "CrawlerPort",
    # Processing
    "TextCleanerPort",
    "ChunkerPort",
    "EmbedderPort",
    "TopicIdentifierPort",
    "EntityExtractorPort",
    "RerankerPort",
    # Export
    "GraphExporterPort",
    "EdgeBuilderPort",
]
