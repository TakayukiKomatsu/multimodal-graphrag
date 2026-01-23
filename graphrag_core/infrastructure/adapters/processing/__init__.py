"""Processing adapters."""

from __future__ import annotations

from .text_cleaner import TextCleaner
from .chunker import SlidingWindowChunker
from .embedder import SentenceTransformerEmbedder
from .topic_identifier import ClusterTopicIdentifier
from .entity_extractor import SpacyEntityExtractor
from .reranker import CrossEncoderReranker, NoOpReranker
from .quality_scorer import ContentQualityScorer, QualityScore
from .deduplicator import ShingleDeduplicator, DedupResult

__all__ = [
    "TextCleaner",
    "SlidingWindowChunker",
    "SentenceTransformerEmbedder",
    "ClusterTopicIdentifier",
    "SpacyEntityExtractor",
    "CrossEncoderReranker",
    "NoOpReranker",
    "ContentQualityScorer",
    "QualityScore",
    "ShingleDeduplicator",
    "DedupResult",
]
