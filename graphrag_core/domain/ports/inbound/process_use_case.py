"""Process use case port - interface for document processing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Topic


@dataclass
class ProcessCommand:
    """Command for processing documents."""

    documents: list[Document]
    chunk_size: int = 1000
    chunk_overlap: float = 0.1
    embedder_type: str = "local"
    embedder_model: str = "all-MiniLM-L6-v2"
    topic_method: str = "cluster"
    num_topics: int | None = None


@dataclass
class ProcessResult:
    """Result of document processing."""

    documents: list[Document]
    chunks: list[Chunk]
    topics: list[Topic]
    errors: list[str] = field(default_factory=list)


class ProcessUseCase(ABC):
    """Port for document processing use case."""

    @abstractmethod
    async def process(self, command: ProcessCommand) -> ProcessResult:
        """Process documents: clean, chunk, embed, identify topics.

        Args:
            command: Process command with documents and options.

        Returns:
            Process result with chunks and topics.
        """
        ...
