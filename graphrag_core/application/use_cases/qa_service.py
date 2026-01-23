"""QA use case implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from graphrag_core.domain.ports.inbound import QAUseCase, QACommand, QAResult

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import EmbedderPort, RerankerPort
    from graphrag_core.domain.entities import Chunk

logger = logging.getLogger(__name__)


class QAService(QAUseCase):
    """Service implementation for question answering."""

    def __init__(
        self,
        embedder: EmbedderPort,
        reranker: RerankerPort,
    ) -> None:
        self._embedder = embedder
        self._reranker = reranker

    async def answer(self, command: QACommand) -> QAResult:
        if not command.chunks:
            return QAResult(query=command.query, results=[], total_candidates=0)

        query_embedding = await self._embedder.embed(command.query)

        candidates = self._retrieve_by_embedding(
            query_embedding,
            command.chunks,
            top_k=min(len(command.chunks), command.top_k * 3),
        )

        if command.use_reranker and len(candidates) > 1:
            passages = [c["text"] for c in candidates]
            reranked = await self._reranker.rerank(command.query, passages, top_k=command.top_k)
            results = [
                {
                    "chunk_id": candidates[idx]["chunk_id"],
                    "text": candidates[idx]["text"],
                    "score": score,
                    "source": candidates[idx]["source"],
                }
                for idx, score in reranked
            ]
        else:
            results = candidates[: command.top_k]

        return QAResult(
            query=command.query,
            results=results,
            total_candidates=len(command.chunks),
        )

    def _retrieve_by_embedding(
        self,
        query_embedding: list[float],
        chunks: list[Chunk],
        top_k: int,
    ) -> list[dict]:
        chunk_embeddings = []
        valid_chunks = []
        for chunk in chunks:
            if chunk.embedding:
                chunk_embeddings.append(chunk.embedding)
                valid_chunks.append(chunk)

        if not chunk_embeddings:
            return [
                {
                    "chunk_id": str(c.id),
                    "text": c.text,
                    "score": 0.0,
                    "source": str(c.document_id),
                }
                for c in chunks[:top_k]
            ]

        query_vec = np.array(query_embedding)
        chunk_vecs = np.array(chunk_embeddings)

        query_norm = np.linalg.norm(query_vec)
        chunk_norms = np.linalg.norm(chunk_vecs, axis=1)

        if query_norm == 0:
            similarities = np.zeros(len(chunk_vecs))
        else:
            similarities = np.dot(chunk_vecs, query_vec) / (chunk_norms * query_norm + 1e-10)

        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            {
                "chunk_id": str(valid_chunks[i].id),
                "text": valid_chunks[i].text,
                "score": float(similarities[i]),
                "source": str(valid_chunks[i].document_id),
            }
            for i in top_indices
        ]
