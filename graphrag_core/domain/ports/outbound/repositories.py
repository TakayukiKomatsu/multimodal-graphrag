"""Repository ports - interfaces for data persistence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Entity, Topic, GraphEdge


class DocumentRepository(ABC):
    """Port for document persistence."""

    @abstractmethod
    async def save(self, document: Document) -> None:
        """Save a document."""
        ...

    @abstractmethod
    async def save_many(self, documents: list[Document]) -> None:
        """Save multiple documents."""
        ...

    @abstractmethod
    async def get_by_id(self, doc_id: UUID) -> Document | None:
        """Get a document by ID."""
        ...

    @abstractmethod
    async def get_all(self) -> list[Document]:
        """Get all documents."""
        ...

    @abstractmethod
    async def delete(self, doc_id: UUID) -> bool:
        """Delete a document by ID."""
        ...


class ChunkRepository(ABC):
    """Port for chunk persistence."""

    @abstractmethod
    async def save(self, chunk: Chunk) -> None:
        """Save a chunk."""
        ...

    @abstractmethod
    async def save_many(self, chunks: list[Chunk]) -> None:
        """Save multiple chunks."""
        ...

    @abstractmethod
    async def get_by_id(self, chunk_id: UUID) -> Chunk | None:
        """Get a chunk by ID."""
        ...

    @abstractmethod
    async def get_by_document_id(self, doc_id: UUID) -> list[Chunk]:
        """Get all chunks for a document."""
        ...

    @abstractmethod
    async def get_all(self) -> list[Chunk]:
        """Get all chunks."""
        ...

    @abstractmethod
    async def delete_by_document_id(self, doc_id: UUID) -> int:
        """Delete all chunks for a document. Returns count deleted."""
        ...


class EntityRepository(ABC):
    """Port for entity persistence."""

    @abstractmethod
    async def save(self, entity: Entity) -> None:
        """Save an entity."""
        ...

    @abstractmethod
    async def save_many(self, entities: list[Entity]) -> None:
        """Save multiple entities."""
        ...

    @abstractmethod
    async def get_by_id(self, entity_id: UUID) -> Entity | None:
        """Get an entity by ID."""
        ...

    @abstractmethod
    async def get_by_name(self, name: str) -> list[Entity]:
        """Get entities by name."""
        ...

    @abstractmethod
    async def get_all(self) -> list[Entity]:
        """Get all entities."""
        ...


class TopicRepository(ABC):
    """Port for topic persistence."""

    @abstractmethod
    async def save(self, topic: Topic) -> None:
        """Save a topic."""
        ...

    @abstractmethod
    async def save_many(self, topics: list[Topic]) -> None:
        """Save multiple topics."""
        ...

    @abstractmethod
    async def get_by_id(self, topic_id: UUID) -> Topic | None:
        """Get a topic by ID."""
        ...

    @abstractmethod
    async def get_all(self) -> list[Topic]:
        """Get all topics."""
        ...


class EdgeRepository(ABC):
    """Port for graph edge persistence."""

    @abstractmethod
    async def save(self, edge: GraphEdge) -> None:
        """Save an edge."""
        ...

    @abstractmethod
    async def save_many(self, edges: list[GraphEdge]) -> None:
        """Save multiple edges."""
        ...

    @abstractmethod
    async def get_by_source(self, source_id: UUID) -> list[GraphEdge]:
        """Get all edges from a source node."""
        ...

    @abstractmethod
    async def get_by_target(self, target_id: UUID) -> list[GraphEdge]:
        """Get all edges to a target node."""
        ...

    @abstractmethod
    async def get_all(self) -> list[GraphEdge]:
        """Get all edges."""
        ...
