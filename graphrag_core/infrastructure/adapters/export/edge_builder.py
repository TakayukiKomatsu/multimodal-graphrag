"""Edge builder adapter."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from graphrag_core.domain.entities import GraphEdge, EdgeType
from graphrag_core.domain.ports.outbound import EdgeBuilderPort

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Entity, Chunk
    import numpy as np

logger = logging.getLogger(__name__)


def _get_numpy():
    """Lazy load numpy."""
    try:
        import numpy as np

        return np
    except ImportError:
        raise RuntimeError("numpy is required for edge building")


class SemanticEdgeBuilder(EdgeBuilderPort):
    """Adapter for building semantic edges between entities."""

    def __init__(
        self,
        similarity_threshold: float = 0.75,
    ) -> None:
        """Initialize edge builder.

        Args:
            similarity_threshold: Minimum similarity for edge creation.
        """
        self._similarity_threshold = similarity_threshold

    async def build_edges(
        self,
        entities: list[Entity],
        chunks: list[Chunk],
        topk: int = 3,
    ) -> list[GraphEdge]:
        """Build semantic edges between entities."""
        if len(entities) < 2:
            return []

        edges: list[GraphEdge] = []
        np = _get_numpy()

        # Build chunk-to-embedding mapping
        chunk_embeddings: dict[str, list[float]] = {}
        for chunk in chunks:
            if chunk.embedding:
                chunk_embeddings[str(chunk.id)] = chunk.embedding

        # Calculate entity embeddings (average of chunk embeddings)
        entity_embeddings: dict[str, Any] = {}
        entity_chunk_sets: dict[str, set[str]] = {}
        for entity in entities:
            unique_chunk_ids = {
                str(cid) for cid in entity.chunk_ids if str(cid) in chunk_embeddings
            }
            if not unique_chunk_ids:
                continue

            embs = [chunk_embeddings[cid] for cid in unique_chunk_ids]
            if embs:
                entity_embeddings[str(entity.id)] = np.mean(embs, axis=0)
                entity_chunk_sets[str(entity.id)] = unique_chunk_ids

        if len(entity_embeddings) < 2:
            logger.warning("Not enough entity embeddings to build edges")
            return []

        # Compute pairwise similarities and build edges
        entity_ids = list(entity_embeddings.keys())
        embeddings_matrix = np.array([entity_embeddings[eid] for eid in entity_ids])

        # Compute cosine similarity matrix
        norms = np.linalg.norm(embeddings_matrix, axis=1, keepdims=True)
        normalized = embeddings_matrix / np.clip(norms, 1e-10, None)
        similarity_matrix = np.nan_to_num(
            normalized @ normalized.T, nan=0.0, posinf=0.0, neginf=0.0
        )

        # Build edges for top-k similar entities
        for i, eid1 in enumerate(entity_ids):
            similarities = similarity_matrix[i]
            # Get top-k indices (excluding self)
            top_indices = np.argsort(similarities)[::-1]

            count = 0
            for j in top_indices:
                if count >= topk:
                    break
                if i == j:
                    continue

                sim = similarities[j]
                if sim < self._similarity_threshold:
                    continue

                eid2 = entity_ids[j]

                # Skip if entities are backed by identical chunk sets (identical context)
                if entity_chunk_sets.get(eid1) == entity_chunk_sets.get(eid2):
                    continue

                # Check if edge already exists (in reverse)
                existing = any(
                    (str(e.source_id) == eid2 and str(e.target_id) == eid1) for e in edges
                )
                if existing:
                    continue

                edges.append(
                    GraphEdge(
                        source_id=eid1,
                        target_id=eid2,
                        edge_type=EdgeType.SIMILAR_TO,
                        weight=float(sim),
                    )
                )
                count += 1

        # Also add co-occurrence edges (entities in same chunk)
        co_occurrence_edges = self._build_cooccurrence_edges(entities, chunks)
        edges.extend(co_occurrence_edges)

        logger.info(f"Built {len(edges)} edges between {len(entities)} entities")
        return edges

    def _build_cooccurrence_edges(
        self,
        entities: list[Entity],
        chunks: list[Chunk],
    ) -> list[GraphEdge]:
        """Build edges for entities that co-occur in the same chunk."""
        edges: list[GraphEdge] = []

        # Build chunk -> entities mapping
        chunk_to_entities: dict[str, list[str]] = {}
        for entity in entities:
            for cid_str in (str(c) for c in entity.chunk_ids):
                if cid_str not in chunk_to_entities:
                    chunk_to_entities[cid_str] = []
                chunk_to_entities[cid_str].append(str(entity.id))

        # Create edges for co-occurring entities
        seen_pairs: set[tuple[str, str]] = set()
        for cid, entity_ids in chunk_to_entities.items():
            if len(entity_ids) < 2:
                continue

            for i, eid1 in enumerate(entity_ids):
                for eid2 in entity_ids[i + 1 :]:
                    pair: tuple[str, str] = (eid1, eid2) if eid1 <= eid2 else (eid2, eid1)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    edges.append(
                        GraphEdge(
                            source_id=eid1,
                            target_id=eid2,
                            edge_type=EdgeType.CO_OCCURS,
                            weight=1.0,
                        )
                    )

        return edges
