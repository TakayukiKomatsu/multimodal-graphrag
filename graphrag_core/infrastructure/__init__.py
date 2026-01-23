"""Infrastructure layer - External adapters and implementations."""

from __future__ import annotations

from .adapters import (
    # Ingestors
    TextIngestor,
    PdfIngestor,
    ImageIngestor,
    AudioIngestor,
    WebIngestor,
    WebCrawler,
    # Processing
    TextCleaner,
    SlidingWindowChunker,
    SentenceTransformerEmbedder,
    ClusterTopicIdentifier,
    SpacyEntityExtractor,
    CrossEncoderReranker,
    NoOpReranker,
    ContentQualityScorer,
    ShingleDeduplicator,
    # Export
    JsonlGraphExporter,
    SemanticEdgeBuilder,
    # Cache
    SqliteCache,
    NullCache,
    # Repositories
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
