"""Processing ports - interfaces for text processing operations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Topic


class TextCleanerPort(ABC):
    """Port for text cleaning operations."""

    @abstractmethod
    async def clean(self, text: str) -> str:
        """Clean raw text.

        Args:
            text: Raw text to clean.

        Returns:
            Cleaned text with normalized whitespace,
            removed control characters, etc.
        """
        ...

    @abstractmethod
    async def clean_document(self, document: Document) -> Document:
        """Clean a document's raw text and update cleaned_text field.

        Args:
            document: Document to clean.

        Returns:
            Document with cleaned_text populated.
        """
        ...


class ChunkerPort(ABC):
    """Port for text chunking operations."""

    @abstractmethod
    async def chunk(
        self,
        document: Document,
        chunk_size: int = 1000,
        overlap: float = 0.1,
    ) -> list[Chunk]:
        """Chunk a document into smaller pieces.

        Args:
            document: Document to chunk.
            chunk_size: Target size of each chunk in characters.
            overlap: Fraction of overlap between chunks (0.0 to 1.0).

        Returns:
            List of chunks with source pointers.
        """
        ...


class EmbedderPort(ABC):
    """Port for text embedding operations."""

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """Generate embedding for text.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector as list of floats.
        """
        ...

    @abstractmethod
    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors.
        """
        ...

    @abstractmethod
    async def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        """Generate embeddings for chunks and update their embedding fields.

        Args:
            chunks: Chunks to embed.

        Returns:
            Chunks with embeddings populated.
        """
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        ...


class TopicIdentifierPort(ABC):
    """Port for topic identification operations."""

    @abstractmethod
    async def identify(
        self,
        chunks: list[Chunk],
        num_topics: int | None = None,
    ) -> tuple[list[Topic], list[Chunk]]:
        """Identify topics from chunks.

        Args:
            chunks: Chunks to analyze for topics.
            num_topics: Optional number of topics to identify.
                       If None, determines automatically.

        Returns:
            Tuple of (topics, updated chunks with topic assignments).
        """
        ...


class EntityExtractorPort(ABC):
    """Port for entity extraction operations."""

    @abstractmethod
    async def extract(self, text: str) -> list[tuple[str, str, int, int]]:
        """Extract entities from text.

        Args:
            text: Text to extract entities from.

        Returns:
            List of (entity_text, entity_type, start_char, end_char) tuples.
        """
        ...

    @abstractmethod
    async def extract_from_chunks(
        self,
        chunks: list[Chunk],
    ) -> list[tuple[str, str, list[str]]]:
        """Extract entities from chunks with source tracking.

        Args:
            chunks: Chunks to extract entities from.

        Returns:
            List of (entity_text, entity_type, list of chunk_ids) tuples.
        """
        ...


class RerankerPort(ABC):
    """Port for reranking retrieved passages."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """Rerank passages for a given query.

        Args:
            query: Query string.
            passages: Passages to rerank.
            top_k: Number of top results to return.

        Returns:
            List of (original_index, score) sorted descending by score.
        """
        ...
