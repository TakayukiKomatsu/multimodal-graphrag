"""Reranker adapter using cross-encoder models."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from graphrag_core.domain.ports.outbound import RerankerPort

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class CrossEncoderReranker(RerankerPort):
    """Reranker using sentence-transformers cross-encoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self._model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self._model_name)
                logger.info(f"Loaded cross-encoder model: {self._model_name}")
            except ImportError:
                logger.warning("sentence-transformers not available for reranking")
        return self._model

    async def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        model = self._get_model()
        if model is None or not passages:
            return [(i, 1.0 / (i + 1)) for i in range(min(top_k, len(passages)))]

        pairs = [(query, p) for p in passages]
        scores = model.predict(pairs)

        indexed_scores = [(i, float(s)) for i, s in enumerate(scores)]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        return indexed_scores[:top_k]


class NoOpReranker(RerankerPort):
    """Fallback reranker that returns passages in original order."""

    async def rerank(
        self,
        query: str,
        passages: list[str],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        return [(i, 1.0 / (i + 1)) for i in range(min(top_k, len(passages)))]
