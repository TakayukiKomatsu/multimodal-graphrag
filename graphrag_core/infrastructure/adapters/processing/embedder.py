"""Embedder adapter."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING

from graphrag_core.domain.entities import Chunk
from graphrag_core.domain.ports.outbound import EmbedderPort

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import CachePort

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder(EmbedderPort):
    """Adapter for embedding using sentence-transformers."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        cache: CachePort | None = None,
        batch_size: int = 32,
    ) -> None:
        """Initialize embedder.

        Args:
            model_name: Sentence transformer model name.
            cache: Optional cache for embeddings.
            batch_size: Batch size for embedding.
        """
        self._model_name = model_name
        self._cache = cache
        self._batch_size = batch_size
        self._model = None
        self._dimension: int | None = None

    def _get_model(self):
        """Lazy load sentence transformer model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self._model_name)
                self._dimension = self._model.get_sentence_embedding_dimension()
                logger.info(f"Loaded embedding model: {self._model_name} (dim={self._dimension})")
            except ImportError:
                logger.error("sentence-transformers not available")
                raise RuntimeError("sentence-transformers not installed")
        return self._model

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        if self._dimension is None:
            self._get_model()
        return self._dimension or 384  # Default for MiniLM

    async def embed(self, text: str) -> list[float]:
        """Generate embedding for text."""
        # Check cache
        if self._cache:
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            cached = await self._cache.get_embedding(text_hash)
            if cached:
                return cached

        model = self._get_model()
        embedding = model.encode(text, convert_to_numpy=True).tolist()

        # Cache result
        if self._cache:
            text_hash = hashlib.sha256(text.encode()).hexdigest()
            await self._cache.set_embedding(text_hash, embedding)

        return embedding

    async def embed_many(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []

        # Check cache for each text
        results: list[list[float] | None] = [None] * len(texts)
        texts_to_embed: list[tuple[int, str]] = []

        if self._cache:
            for i, text in enumerate(texts):
                text_hash = hashlib.sha256(text.encode()).hexdigest()
                cached = await self._cache.get_embedding(text_hash)
                if cached:
                    results[i] = cached
                else:
                    texts_to_embed.append((i, text))
        else:
            texts_to_embed = list(enumerate(texts))

        # Embed uncached texts
        if texts_to_embed:
            model = self._get_model()
            indices, texts_only = zip(*texts_to_embed)

            embeddings = model.encode(
                list(texts_only),
                convert_to_numpy=True,
                batch_size=self._batch_size,
                show_progress_bar=len(texts_only) > 100,
            )

            for i, idx in enumerate(indices):
                embedding = embeddings[i].tolist()
                results[idx] = embedding

                # Cache result
                if self._cache:
                    text_hash = hashlib.sha256(texts_only[i].encode()).hexdigest()
                    await self._cache.set_embedding(text_hash, embedding)

        return [r for r in results if r is not None]

    async def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        """Generate embeddings for chunks and update their embedding fields."""
        if not chunks:
            return chunks

        texts = [c.text for c in chunks]
        embeddings = await self.embed_many(texts)

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        logger.debug(f"Generated embeddings for {len(chunks)} chunks")
        return chunks
