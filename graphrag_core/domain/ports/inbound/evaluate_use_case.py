"""Evaluate use case port - interface for pipeline evaluation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Topic, Entity, GraphEdge


@dataclass
class EvaluateCommand:
    """Command for evaluating pipeline output."""

    documents: list[Document]
    chunks: list[Chunk]
    topics: list[Topic]
    entities: list[Entity]
    edges: list[GraphEdge]
    output_dir: Path | None = None


@dataclass
class EvaluateResult:
    """Result of evaluation."""

    overall_score: float
    summary: dict[str, Any]
    retrieval_checks: dict[str, Any]
    topic_diversity: dict[str, Any]
    graph_checks: dict[str, Any]
    entity_coverage: dict[str, Any]
    warnings: list[str]
    report_path: Path | None = None


class EvaluateUseCase(ABC):
    """Port for pipeline evaluation use case."""

    @abstractmethod
    async def evaluate(self, command: EvaluateCommand) -> EvaluateResult:
        """Evaluate pipeline output quality.

        Args:
            command: Evaluate command with all data.

        Returns:
            Evaluation result with scores and metrics.
        """
        ...
