"""In-memory repository implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from graphrag_core.domain.ports.outbound import (
    DocumentRepository,
    ChunkRepository,
    EntityRepository,
    TopicRepository,
    EdgeRepository,
)

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Entity, Topic, GraphEdge


class InMemoryDocumentRepository(DocumentRepository):
    """In-memory implementation of document repository."""

    def __init__(self) -> None:
        self._store: dict[UUID, Document] = {}

    async def save(self, document: Document) -> None:
        """Save a document."""
        self._store[document.id] = document

    async def save_many(self, documents: list[Document]) -> None:
        """Save multiple documents."""
        for doc in documents:
            self._store[doc.id] = doc

    async def get_by_id(self, doc_id: UUID) -> Document | None:
        """Get a document by ID."""
        return self._store.get(doc_id)

    async def get_all(self) -> list[Document]:
        """Get all documents."""
        return list(self._store.values())

    async def delete(self, doc_id: UUID) -> bool:
        """Delete a document by ID."""
        if doc_id in self._store:
            del self._store[doc_id]
            return True
        return False


class InMemoryChunkRepository(ChunkRepository):
    """In-memory implementation of chunk repository."""

    def __init__(self) -> None:
        self._store: dict[UUID, Chunk] = {}

    async def save(self, chunk: Chunk) -> None:
        """Save a chunk."""
        self._store[chunk.id] = chunk

    async def save_many(self, chunks: list[Chunk]) -> None:
        """Save multiple chunks."""
        for chunk in chunks:
            self._store[chunk.id] = chunk

    async def get_by_id(self, chunk_id: UUID) -> Chunk | None:
        """Get a chunk by ID."""
        return self._store.get(chunk_id)

    async def get_by_document_id(self, doc_id: UUID) -> list[Chunk]:
        """Get all chunks for a document."""
        return [c for c in self._store.values() if c.document_id == doc_id]

    async def get_all(self) -> list[Chunk]:
        """Get all chunks."""
        return list(self._store.values())

    async def delete_by_document_id(self, doc_id: UUID) -> int:
        """Delete all chunks for a document. Returns count deleted."""
        to_delete = [cid for cid, c in self._store.items() if c.document_id == doc_id]
        for cid in to_delete:
            del self._store[cid]
        return len(to_delete)


class InMemoryEntityRepository(EntityRepository):
    """In-memory implementation of entity repository."""

    def __init__(self) -> None:
        self._store: dict[UUID, Entity] = {}

    async def save(self, entity: Entity) -> None:
        """Save an entity."""
        self._store[entity.id] = entity

    async def save_many(self, entities: list[Entity]) -> None:
        """Save multiple entities."""
        for entity in entities:
            self._store[entity.id] = entity

    async def get_by_id(self, entity_id: UUID) -> Entity | None:
        """Get an entity by ID."""
        return self._store.get(entity_id)

    async def get_by_name(self, name: str) -> list[Entity]:
        """Get entities by name."""
        return [e for e in self._store.values() if e.name == name]

    async def get_all(self) -> list[Entity]:
        """Get all entities."""
        return list(self._store.values())


class InMemoryTopicRepository(TopicRepository):
    """In-memory implementation of topic repository."""

    def __init__(self) -> None:
        self._store: dict[UUID, Topic] = {}

    async def save(self, topic: Topic) -> None:
        """Save a topic."""
        self._store[topic.id] = topic

    async def save_many(self, topics: list[Topic]) -> None:
        """Save multiple topics."""
        for topic in topics:
            self._store[topic.id] = topic

    async def get_by_id(self, topic_id: UUID) -> Topic | None:
        """Get a topic by ID."""
        return self._store.get(topic_id)

    async def get_all(self) -> list[Topic]:
        """Get all topics."""
        return list(self._store.values())


class InMemoryEdgeRepository(EdgeRepository):
    """In-memory implementation of edge repository."""

    def __init__(self) -> None:
        self._store: dict[UUID, GraphEdge] = {}

    async def save(self, edge: GraphEdge) -> None:
        """Save an edge."""
        self._store[edge.id] = edge

    async def save_many(self, edges: list[GraphEdge]) -> None:
        """Save multiple edges."""
        for edge in edges:
            self._store[edge.id] = edge

    async def get_by_source(self, source_id: UUID) -> list[GraphEdge]:
        """Get all edges from a source node."""
        return [e for e in self._store.values() if e.source_id == source_id]

    async def get_by_target(self, target_id: UUID) -> list[GraphEdge]:
        """Get all edges to a target node."""
        return [e for e in self._store.values() if e.target_id == target_id]

    async def get_all(self) -> list[GraphEdge]:
        """Get all edges."""
        return list(self._store.values())
