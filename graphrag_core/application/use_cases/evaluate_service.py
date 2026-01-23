"""Evaluate use case implementation."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from graphrag_core.domain.ports.inbound import (
    EvaluateUseCase,
    EvaluateCommand,
    EvaluateResult,
)

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Topic, Entity, GraphEdge

logger = logging.getLogger(__name__)


class EvaluateService(EvaluateUseCase):
    """Service implementation for pipeline evaluation."""

    async def evaluate(self, command: EvaluateCommand) -> EvaluateResult:
        """Evaluate pipeline output quality."""
        warnings: list[str] = []

        # Perform various checks
        retrieval_checks = self._check_retrieval_quality(command.chunks)
        topic_diversity = self._check_topic_diversity(command.topics, command.chunks)
        graph_checks = self._check_graph_quality(command.entities, command.edges)
        entity_coverage = self._check_entity_coverage(command.entities, command.chunks)

        # Collect warnings
        warnings.extend(retrieval_checks.get("warnings", []))
        warnings.extend(topic_diversity.get("warnings", []))
        warnings.extend(graph_checks.get("warnings", []))
        warnings.extend(entity_coverage.get("warnings", []))

        # Calculate overall score (weighted average)
        scores = [
            retrieval_checks.get("score", 0) * 0.3,
            topic_diversity.get("score", 0) * 0.2,
            graph_checks.get("score", 0) * 0.3,
            entity_coverage.get("score", 0) * 0.2,
        ]
        overall_score = sum(scores)

        # Build summary
        summary = {
            "documents": len(command.documents),
            "chunks": len(command.chunks),
            "topics": len(command.topics),
            "entities": len(command.entities),
            "edges": len(command.edges),
            "overall_score": round(overall_score, 2),
            "warnings_count": len(warnings),
        }

        # Write report if output_dir specified
        report_path = None
        if command.output_dir:
            report_path = await self._write_report(
                output_dir=command.output_dir,
                summary=summary,
                retrieval_checks=retrieval_checks,
                topic_diversity=topic_diversity,
                graph_checks=graph_checks,
                entity_coverage=entity_coverage,
                warnings=warnings,
            )

        return EvaluateResult(
            overall_score=overall_score,
            summary=summary,
            retrieval_checks=retrieval_checks,
            topic_diversity=topic_diversity,
            graph_checks=graph_checks,
            entity_coverage=entity_coverage,
            warnings=warnings,
            report_path=report_path,
        )

    def _check_retrieval_quality(self, chunks: list[Chunk]) -> dict[str, Any]:
        """Check retrieval quality based on chunk characteristics."""
        if not chunks:
            return {
                "score": 0,
                "warnings": ["No chunks to evaluate"],
                "metrics": {},
            }

        warnings = []

        # Check embedding coverage
        chunks_with_embeddings = sum(1 for c in chunks if c.embedding)
        embedding_coverage = chunks_with_embeddings / len(chunks)

        if embedding_coverage < 1.0:
            warnings.append(f"Only {embedding_coverage:.1%} of chunks have embeddings")

        # Check chunk sizes
        sizes = [len(c.text) for c in chunks]
        avg_size = sum(sizes) / len(sizes)
        min_size = min(sizes)
        max_size = max(sizes)

        if min_size < 50:
            warnings.append(f"Some chunks are very small ({min_size} chars)")
        if max_size > 5000:
            warnings.append(f"Some chunks are very large ({max_size} chars)")

        # Score based on embedding coverage and size distribution
        size_variance = sum((s - avg_size) ** 2 for s in sizes) / len(sizes)
        size_score = max(0, 1 - (size_variance / (avg_size ** 2)))

        score = (embedding_coverage * 0.7 + size_score * 0.3) * 100

        return {
            "score": round(score, 2),
            "warnings": warnings,
            "metrics": {
                "total_chunks": len(chunks),
                "chunks_with_embeddings": chunks_with_embeddings,
                "embedding_coverage": round(embedding_coverage, 3),
                "avg_chunk_size": round(avg_size, 1),
                "min_chunk_size": min_size,
                "max_chunk_size": max_size,
            },
        }

    def _check_topic_diversity(
        self,
        topics: list[Topic],
        chunks: list[Chunk],
    ) -> dict[str, Any]:
        """Check topic diversity and distribution."""
        if not topics:
            return {
                "score": 50,  # Neutral if no topics
                "warnings": ["No topics identified"],
                "metrics": {},
            }

        warnings = []

        # Check topic distribution across chunks
        topic_counts = Counter(c.topic_id for c in chunks if c.topic_id)

        if not topic_counts:
            return {
                "score": 50,
                "warnings": ["No chunks assigned to topics"],
                "metrics": {"total_topics": len(topics)},
            }

        # Check for imbalanced topics
        max_count = max(topic_counts.values())
        min_count = min(topic_counts.values())

        if len(topic_counts) > 1 and max_count > min_count * 10:
            warnings.append("Topic distribution is highly imbalanced")

        # Check for orphan topics (no chunks)
        orphan_topics = len(topics) - len(topic_counts)
        if orphan_topics > 0:
            warnings.append(f"{orphan_topics} topics have no assigned chunks")

        # Score based on balance and coverage
        balance_score = min_count / max_count if max_count > 0 else 0
        coverage_score = len(topic_counts) / len(topics) if topics else 0

        score = (balance_score * 0.5 + coverage_score * 0.5) * 100

        return {
            "score": round(score, 2),
            "warnings": warnings,
            "metrics": {
                "total_topics": len(topics),
                "topics_with_chunks": len(topic_counts),
                "max_chunks_per_topic": max_count,
                "min_chunks_per_topic": min_count,
                "balance_ratio": round(min_count / max_count, 3) if max_count > 0 else 0,
            },
        }

    def _check_graph_quality(
        self,
        entities: list[Entity],
        edges: list[GraphEdge],
    ) -> dict[str, Any]:
        """Check graph quality metrics."""
        if not entities:
            return {
                "score": 0,
                "warnings": ["No entities extracted"],
                "metrics": {},
            }

        warnings = []

        # Check edge coverage
        edge_sources = {e.source_id for e in edges}
        edge_targets = {e.target_id for e in edges}
        connected_entities = edge_sources | edge_targets

        entity_ids = {e.id for e in entities}
        connected_ratio = len(connected_entities & entity_ids) / len(entities)

        if connected_ratio < 0.5:
            warnings.append(f"Only {connected_ratio:.1%} of entities are connected")

        # Check graph density
        max_edges = len(entities) * (len(entities) - 1)
        density = len(edges) / max_edges if max_edges > 0 else 0

        if density > 0.5:
            warnings.append("Graph is very dense, might be over-connected")

        # Check for isolated subgraphs (simplified check)
        avg_degree = len(edges) * 2 / len(entities) if entities else 0

        if avg_degree < 1:
            warnings.append("Average node degree is low, graph may be fragmented")

        score = (connected_ratio * 0.6 + min(density * 2, 1) * 0.4) * 100

        return {
            "score": round(score, 2),
            "warnings": warnings,
            "metrics": {
                "total_entities": len(entities),
                "total_edges": len(edges),
                "connected_entities": len(connected_entities & entity_ids),
                "connected_ratio": round(connected_ratio, 3),
                "graph_density": round(density, 4),
                "avg_degree": round(avg_degree, 2),
            },
        }

    def _check_entity_coverage(
        self,
        entities: list[Entity],
        chunks: list[Chunk],
    ) -> dict[str, Any]:
        """Check entity coverage across chunks."""
        if not entities or not chunks:
            return {
                "score": 0 if not chunks else 50,
                "warnings": ["No entities or chunks to evaluate"],
                "metrics": {},
            }

        warnings = []

        # Check chunks per entity
        chunks_per_entity = [len(e.chunk_ids) for e in entities]
        avg_chunks = sum(chunks_per_entity) / len(chunks_per_entity)

        if avg_chunks < 1:
            warnings.append("Many entities appear in very few chunks")

        # Check entity type distribution
        type_counts = Counter(e.entity_type.value for e in entities)

        # Check for entity coverage across chunks
        chunk_ids_with_entities = set()
        for entity in entities:
            chunk_ids_with_entities.update(entity.chunk_ids)

        chunk_coverage = len(chunk_ids_with_entities) / len(chunks)

        if chunk_coverage < 0.5:
            warnings.append(f"Only {chunk_coverage:.1%} of chunks have entities")

        score = (chunk_coverage * 0.6 + min(avg_chunks / 3, 1) * 0.4) * 100

        return {
            "score": round(score, 2),
            "warnings": warnings,
            "metrics": {
                "total_entities": len(entities),
                "avg_chunks_per_entity": round(avg_chunks, 2),
                "entity_type_distribution": dict(type_counts),
                "chunks_with_entities": len(chunk_ids_with_entities),
                "chunk_coverage": round(chunk_coverage, 3),
            },
        }

    async def _write_report(
        self,
        output_dir: Path,
        summary: dict[str, Any],
        retrieval_checks: dict[str, Any],
        topic_diversity: dict[str, Any],
        graph_checks: dict[str, Any],
        entity_coverage: dict[str, Any],
        warnings: list[str],
    ) -> Path:
        """Write evaluation report to file."""
        output_dir.mkdir(parents=True, exist_ok=True)

        report = {
            "summary": summary,
            "retrieval_checks": retrieval_checks,
            "topic_diversity": topic_diversity,
            "graph_checks": graph_checks,
            "entity_coverage": entity_coverage,
            "warnings": warnings,
        }

        report_path = output_dir / "evaluation_report.json"
        report_path.write_text(json.dumps(report, indent=2))

        logger.info(f"Evaluation report written to {report_path}")

        return report_path
