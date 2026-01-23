"""Export port - interface for data export operations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Topic, Entity, GraphEdge


class GraphExporterPort(ABC):
    """Port for exporting graph data."""

    @abstractmethod
    async def export_jsonl(
        self,
        output_dir: Path,
        documents: list[Document],
        chunks: list[Chunk],
        topics: list[Topic],
        entities: list[Entity],
        edges: list[GraphEdge],
    ) -> dict[str, Path]:
        """Export data to JSONL files.

        Args:
            output_dir: Directory to write files to.
            documents: Documents to export.
            chunks: Chunks to export.
            topics: Topics to export.
            entities: Entities to export.
            edges: Graph edges to export.

        Returns:
            Dict mapping entity type to file path.
        """
        ...

    @abstractmethod
    async def export_parquet(
        self,
        output_dir: Path,
        documents: list[Document],
        chunks: list[Chunk],
        topics: list[Topic],
        entities: list[Entity],
        edges: list[GraphEdge],
    ) -> dict[str, Path]:
        """Export data to Parquet files.

        Args:
            output_dir: Directory to write files to.
            documents: Documents to export.
            chunks: Chunks to export.
            topics: Topics to export.
            entities: Entities to export.
            edges: Graph edges to export.

        Returns:
            Dict mapping entity type to file path.
        """
        ...

    @abstractmethod
    async def generate_manifest(
        self,
        output_dir: Path,
        files: dict[str, Path],
        config: dict[str, Any],
    ) -> Path:
        """Generate manifest file with export metadata.

        Args:
            output_dir: Output directory.
            files: Dict of exported files.
            config: Configuration used for pipeline.

        Returns:
            Path to manifest file.
        """
        ...


class EdgeBuilderPort(ABC):
    """Port for building semantic edges between entities."""

    @abstractmethod
    async def build_edges(
        self,
        entities: list[Entity],
        chunks: list[Chunk],
        topk: int = 3,
    ) -> list[GraphEdge]:
        """Build semantic edges between entities.

        Args:
            entities: Entities to connect.
            chunks: Chunks for context.
            topk: Number of top similar entities to connect.

        Returns:
            List of graph edges.
        """
        ...
