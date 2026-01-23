"""Tests for infrastructure processing adapters."""

from __future__ import annotations

import pytest
from uuid import uuid4

from graphrag_core.infrastructure.adapters.processing import (
    TextCleaner,
    SlidingWindowChunker,
)
from graphrag_core.domain.entities import Document, Modality


class TestTextCleaner:
    """Tests for TextCleaner."""

    @pytest.fixture
    def cleaner(self):
        """Create text cleaner."""
        return TextCleaner()

    @pytest.mark.asyncio
    async def test_clean_whitespace(self, cleaner):
        """Test whitespace normalization."""
        text = "Hello    world\n\n\n\nTest"
        cleaned = await cleaner.clean(text)
        assert "    " not in cleaned
        assert "\n\n\n" not in cleaned

    @pytest.mark.asyncio
    async def test_clean_document(self, cleaner):
        """Test cleaning a document."""
        doc = Document(
            source_path="test.txt",
            modality=Modality.TEXT,
            raw_text="  Hello   world  \n\n\nTest  ",
        )
        cleaned_doc = await cleaner.clean_document(doc)
        assert cleaned_doc.cleaned_text
        assert cleaned_doc.cleaned_text.startswith("Hello")


class TestSlidingWindowChunker:
    """Tests for SlidingWindowChunker."""

    @pytest.fixture
    def chunker(self):
        """Create chunker."""
        return SlidingWindowChunker()

    @pytest.mark.asyncio
    async def test_chunk_document(self, chunker):
        """Test chunking a document."""
        doc = Document(
            source_path="test.txt",
            modality=Modality.TEXT,
            raw_text="This is a test. " * 100,
            cleaned_text="This is a test. " * 100,
        )
        chunks = await chunker.chunk(doc, chunk_size=200, overlap=0.1)
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.document_id == doc.id
            assert len(chunk.text) > 0

    @pytest.mark.asyncio
    async def test_chunk_empty_document(self, chunker):
        """Test chunking an empty document."""
        doc = Document(
            source_path="test.txt",
            modality=Modality.TEXT,
            raw_text="",
        )
        chunks = await chunker.chunk(doc)
        assert len(chunks) == 0

    @pytest.mark.asyncio
    async def test_chunk_preserves_source_info(self, chunker):
        """Test that chunks preserve source information."""
        doc = Document(
            source_path="test.txt",
            modality=Modality.TEXT,
            cleaned_text="Test content for chunking. " * 50,
        )
        chunks = await chunker.chunk(doc, chunk_size=100)
        for chunk in chunks:
            assert chunk.source_pointer is not None
            assert chunk.source_pointer.start_char >= 0
