"""Tests for application services."""

from __future__ import annotations

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from graphrag_core.application import IngestService, ProcessService
from graphrag_core.domain.entities import Document, Chunk, Modality, SourcePointer
from graphrag_core.domain.ports.inbound import IngestFilesCommand, ProcessCommand


class TestIngestService:
    """Tests for IngestService."""

    @pytest.fixture
    def mock_text_ingestor(self):
        """Create mock text ingestor."""
        ingestor = MagicMock()
        ingestor.supports.return_value = True

        async def mock_ingest(source):
            return Document(
                source_path=str(source),
                modality=Modality.TEXT,
                raw_text="Test content",
            )
        ingestor.ingest = mock_ingest
        return ingestor

    @pytest.fixture
    def ingest_service(self, mock_text_ingestor):
        """Create ingest service with mock."""
        return IngestService(
            ingestors={"text": mock_text_ingestor},
            crawler=None,
            cache=None,
        )

    @pytest.mark.asyncio
    async def test_ingest_files(self, ingest_service, temp_dir):
        """Test ingesting files."""
        # Create test file
        test_file = temp_dir / "test.txt"
        test_file.write_text("Test content")

        command = IngestFilesCommand(paths=[test_file])
        result = await ingest_service.ingest_files(command)

        assert len(result.documents) == 1
        assert result.documents[0].modality == Modality.TEXT

    @pytest.mark.asyncio
    async def test_ingest_missing_file(self, ingest_service, temp_dir):
        """Test ingesting a missing file."""
        missing = temp_dir / "missing.txt"
        command = IngestFilesCommand(paths=[missing])
        result = await ingest_service.ingest_files(command)

        assert len(result.documents) == 0
        assert len(result.errors) == 1
        assert "not found" in result.errors[0].lower()


class TestProcessService:
    """Tests for ProcessService."""

    @pytest.fixture
    def mock_dependencies(self):
        """Create mock processing dependencies."""
        cleaner = MagicMock()

        async def mock_clean_document(doc):
            doc.cleaned_text = doc.raw_text.strip()
            return doc
        cleaner.clean_document = mock_clean_document

        chunker = MagicMock()

        async def mock_chunk(document, **kwargs):
            return [
                Chunk(
                    document_id=document.id,
                    raw_text=document.cleaned_text,
                    source_pointer=SourcePointer(start_char=0, end_char=len(document.cleaned_text)),
                )
            ]
        chunker.chunk = mock_chunk

        embedder = MagicMock()

        async def mock_embed_chunks(chunks):
            for chunk in chunks:
                chunk.embedding = [0.1] * 384
            return chunks
        embedder.embed_chunks = mock_embed_chunks

        topic_identifier = MagicMock()

        async def mock_identify(chunks, **kwargs):
            return [], chunks
        topic_identifier.identify = mock_identify

        return cleaner, chunker, embedder, topic_identifier

    @pytest.fixture
    def process_service(self, mock_dependencies):
        """Create process service with mocks."""
        cleaner, chunker, embedder, topic_identifier = mock_dependencies
        return ProcessService(
            text_cleaner=cleaner,
            chunker=chunker,
            embedder=embedder,
            topic_identifier=topic_identifier,
            cache=None,
        )

    @pytest.mark.asyncio
    async def test_process_documents(self, process_service):
        """Test processing documents."""
        docs = [
            Document(
                source_path="test.txt",
                modality=Modality.TEXT,
                raw_text="Test content for processing.",
            )
        ]
        command = ProcessCommand(documents=docs)
        result = await process_service.process(command)

        assert len(result.documents) == 1
        assert len(result.chunks) >= 1
        assert result.chunks[0].embedding is not None
