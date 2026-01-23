"""QA use case port - interface for question answering over chunks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Chunk


@dataclass
class QACommand:
    """Command for answering a question over indexed chunks."""

    query: str
    chunks: list[Chunk]
    top_k: int = 5
    use_reranker: bool = True


@dataclass
class QAResult:
    """Result of QA query."""

    query: str
    results: list[dict]
    total_candidates: int


class QAUseCase(ABC):
    """Port for question answering use case."""

    @abstractmethod
    async def answer(self, command: QACommand) -> QAResult:
        """Answer a question using indexed chunks.

        Args:
            command: QA command with query and chunks.

        Returns:
            QA result with ranked passages.
        """
        ...
