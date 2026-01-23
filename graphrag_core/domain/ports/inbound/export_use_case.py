"""Export use case port - interface for exporting graph data."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Topic, Entity, GraphEdge


@dataclass
class ExportCommand:
    """Command for exporting data."""

    output_dir: Path
    documents: list[Document]
    chunks: list[Chunk]
    topics: list[Topic]
    entities: list[Entity]
    edges: list[GraphEdge]
    config: dict[str, Any] = field(default_factory=dict)
    format: str = "jsonl"  # jsonl or parquet


@dataclass
class ExportResult:
    """Result of export."""

    output_dir: Path
    files: dict[str, Path]
    manifest: dict[str, Any]
    errors: list[str] = field(default_factory=list)


class ExportUseCase(ABC):
    """Port for data export use case."""

    @abstractmethod
    async def export(self, command: ExportCommand) -> ExportResult:
        """Export data to files.

        Args:
            command: Export command with all data.

        Returns:
            Export result with file paths.
        """
        ...
