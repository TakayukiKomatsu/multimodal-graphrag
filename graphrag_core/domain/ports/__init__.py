"""Domain ports - interfaces for hexagonal architecture."""

from .inbound import (
    IngestUseCase,
    IngestFilesCommand,
    IngestUrlsCommand,
    IngestResult,
    ProcessUseCase,
    ProcessCommand,
    ProcessResult,
    EnrichUseCase,
    EnrichCommand,
    EnrichResult,
    ExportUseCase,
    ExportCommand,
    ExportResult,
    EvaluateUseCase,
    EvaluateCommand,
    EvaluateResult,
)
from .outbound import (
    # Repositories
    DocumentRepository,
    ChunkRepository,
    EntityRepository,
    TopicRepository,
    EdgeRepository,
    # Cache
    CachePort,
    # Ingestors
    IngestorPort,
    TextIngestorPort,
    PdfIngestorPort,
    ImageIngestorPort,
    AudioIngestorPort,
    WebIngestorPort,
    CrawlerPort,
    # Processing
    TextCleanerPort,
    ChunkerPort,
    EmbedderPort,
    TopicIdentifierPort,
    EntityExtractorPort,
    # Export
    GraphExporterPort,
    EdgeBuilderPort,
)

__all__ = [
    # Inbound Use Cases
    "IngestUseCase",
    "IngestFilesCommand",
    "IngestUrlsCommand",
    "IngestResult",
    "ProcessUseCase",
    "ProcessCommand",
    "ProcessResult",
    "EnrichUseCase",
    "EnrichCommand",
    "EnrichResult",
    "ExportUseCase",
    "ExportCommand",
    "ExportResult",
    "EvaluateUseCase",
    "EvaluateCommand",
    "EvaluateResult",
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
    # Export
    "GraphExporterPort",
    "EdgeBuilderPort",
]
