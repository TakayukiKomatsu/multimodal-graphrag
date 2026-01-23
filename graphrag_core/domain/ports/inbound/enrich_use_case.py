"""Enrich use case port - interface for entity extraction and graph building."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Topic, Entity, GraphEdge


@dataclass
class EnrichCommand:
    """Command for enriching processed data."""

    documents: list[Document]
    chunks: list[Chunk]
    topics: list[Topic]
    entity_extractor: str = "local"
    build_edges: bool = True
    topk_similarity: int = 3


@dataclass
class EnrichResult:
    """Result of enrichment."""

    entities: list[Entity]
    edges: list[GraphEdge]
    errors: list[str] = field(default_factory=list)


class EnrichUseCase(ABC):
    """Port for data enrichment use case."""

    @abstractmethod
    async def enrich(self, command: EnrichCommand) -> EnrichResult:
        """Enrich data with entities and graph edges.

        Args:
            command: Enrich command with processed data.

        Returns:
            Enrich result with entities and edges.
        """
        ...
