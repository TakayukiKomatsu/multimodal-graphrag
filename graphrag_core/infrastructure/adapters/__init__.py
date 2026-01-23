"""Infrastructure adapters."""

from __future__ import annotations

from .ingestors import (
    TextIngestor,
    PdfIngestor,
    ImageIngestor,
    AudioIngestor,
    WebIngestor,
    WebCrawler,
)
from .processing import (
    TextCleaner,
    SlidingWindowChunker,
    SentenceTransformerEmbedder,
    ClusterTopicIdentifier,
    SpacyEntityExtractor,
    CrossEncoderReranker,
    NoOpReranker,
    ContentQualityScorer,
    ShingleDeduplicator,
)
from .export import (
    JsonlGraphExporter,
    SemanticEdgeBuilder,
)
from .cache import SqliteCache, NullCache
from .repositories import (
    InMemoryDocumentRepository,
    InMemoryChunkRepository,
    InMemoryEntityRepository,
    InMemoryTopicRepository,
    InMemoryEdgeRepository,
)

__all__ = [
    # Ingestors
    "TextIngestor",
    "PdfIngestor",
    "ImageIngestor",
    "AudioIngestor",
    "WebIngestor",
    "WebCrawler",
    # Processing
    "TextCleaner",
    "SlidingWindowChunker",
    "SentenceTransformerEmbedder",
    "ClusterTopicIdentifier",
    "SpacyEntityExtractor",
    "CrossEncoderReranker",
    "NoOpReranker",
    "ContentQualityScorer",
    "ShingleDeduplicator",
    # Export
    "JsonlGraphExporter",
    "SemanticEdgeBuilder",
    # Cache
    "SqliteCache",
    "NullCache",
    # Repositories
    "InMemoryDocumentRepository",
    "InMemoryChunkRepository",
    "InMemoryEntityRepository",
    "InMemoryTopicRepository",
    "InMemoryEdgeRepository",
]
