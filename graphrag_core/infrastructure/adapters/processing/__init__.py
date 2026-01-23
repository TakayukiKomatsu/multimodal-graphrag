"""Processing adapters."""

from __future__ import annotations

from .text_cleaner import TextCleaner
from .chunker import SlidingWindowChunker
from .embedder import SentenceTransformerEmbedder
from .topic_identifier import ClusterTopicIdentifier
from .entity_extractor import SpacyEntityExtractor

__all__ = [
    "TextCleaner",
    "SlidingWindowChunker",
    "SentenceTransformerEmbedder",
    "ClusterTopicIdentifier",
    "SpacyEntityExtractor",
]
