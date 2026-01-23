"""Tests for domain entities."""

from __future__ import annotations

import pytest
from uuid import uuid4

from graphrag_core.domain.entities import (
    Document,
    Chunk,
    Entity,
    Topic,
    GraphEdge,
    Modality,
    EntityType,
    EdgeType,
    SourcePointer,
)


class TestDocument:
    """Tests for Document entity."""

    def test_create_document(self):
        """Test creating a document."""
        doc = Document(
            source_path="/path/to/file.txt",
            modality=Modality.TEXT,
            raw_text="Hello world",
        )
        assert doc.source_path == "/path/to/file.txt"
        assert doc.modality == Modality.TEXT
        assert doc.raw_text == "Hello world"
        assert doc.id is not None

    def test_document_modalities(self):
        """Test different modalities."""
        for modality in Modality:
            doc = Document(modality=modality)
            assert doc.modality == modality


class TestChunk:
    """Tests for Chunk entity."""

    def test_create_chunk(self):
        """Test creating a chunk."""
        doc_id = uuid4()
        chunk = Chunk(
            document_id=doc_id,
            raw_text="Sample chunk text",
            source_pointer=SourcePointer(start_char=0, end_char=17),
        )
        assert chunk.document_id == doc_id
        assert chunk.raw_text == "Sample chunk text"
        assert chunk.text == "Sample chunk text"  # Uses raw_text when cleaned_text is empty

    def test_chunk_with_embedding(self):
        """Test chunk with embedding."""
        chunk = Chunk(
            document_id=uuid4(),
            raw_text="Test",
            embedding=[0.1, 0.2, 0.3],
        )
        assert chunk.embedding == [0.1, 0.2, 0.3]
        assert chunk.has_embedding is True

    def test_chunk_without_embedding(self):
        """Test chunk without embedding."""
        chunk = Chunk(
            document_id=uuid4(),
            raw_text="Test",
        )
        assert chunk.has_embedding is False


class TestEntity:
    """Tests for Entity."""

    def test_create_entity(self):
        """Test creating an entity."""
        chunk_id = uuid4()
        entity = Entity(
            name="John Doe",
            entity_type=EntityType.PERSON,
            chunk_ids=[chunk_id],
        )
        assert entity.name == "John Doe"
        assert entity.entity_type == EntityType.PERSON
        assert len(entity.chunk_ids) == 1
        assert entity.normalized_name == "john doe"

    def test_entity_types(self):
        """Test different entity types."""
        assert EntityType.PERSON.value == "PERSON"
        assert EntityType.ORG.value == "ORG"
        assert EntityType.LOCATION.value == "LOCATION"


class TestTopic:
    """Tests for Topic entity."""

    def test_create_topic(self):
        """Test creating a topic."""
        topic = Topic(
            id="topic_1",
            label="Technology",
            keywords=["software", "hardware", "innovation"],
            chunk_count=5,
        )
        assert topic.label == "Technology"
        assert "software" in topic.keywords
        assert topic.chunk_count == 5


class TestGraphEdge:
    """Tests for GraphEdge entity."""

    def test_create_edge(self):
        """Test creating an edge."""
        edge = GraphEdge(
            source_id="node1",
            target_id="node2",
            edge_type=EdgeType.SIMILAR_TO,
            weight=0.85,
        )
        assert edge.source_id == "node1"
        assert edge.target_id == "node2"
        assert edge.edge_type == EdgeType.SIMILAR_TO
        assert edge.weight == 0.85

    def test_edge_types(self):
        """Test different edge types."""
        assert EdgeType.CONTAINS.value == "CONTAINS"
        assert EdgeType.SIMILAR_TO.value == "SIMILAR_TO"
        assert EdgeType.MENTIONS.value == "MENTIONS"
