"""Tests for infrastructure ingestors."""

from __future__ import annotations

import pytest
from pathlib import Path

from graphrag_core.infrastructure.adapters.ingestors import TextIngestor, WebIngestor
from graphrag_core.domain.entities import Modality


class TestTextIngestor:
    """Tests for TextIngestor."""

    @pytest.fixture
    def ingestor(self):
        """Create text ingestor."""
        return TextIngestor()

    def test_supports_txt(self, ingestor):
        """Test that .txt files are supported."""
        assert ingestor.supports(Path("test.txt"))
        assert ingestor.supports(Path("test.md"))
        assert ingestor.supports(Path("test.json"))

    def test_not_supports_pdf(self, ingestor):
        """Test that .pdf files are not supported."""
        assert not ingestor.supports(Path("test.pdf"))
        assert not ingestor.supports(Path("test.png"))

    @pytest.mark.asyncio
    async def test_ingest_text_file(self, ingestor, sample_text_file):
        """Test ingesting a text file."""
        doc = await ingestor.ingest(sample_text_file)
        assert doc.modality == Modality.TEXT
        assert "sample document" in doc.raw_text
        assert doc.source_path == str(sample_text_file)


class TestWebIngestor:
    """Tests for WebIngestor."""

    @pytest.fixture
    def ingestor(self):
        """Create web ingestor."""
        return WebIngestor()

    def test_supports_url(self, ingestor):
        """Test that URLs are supported."""
        assert ingestor.supports("https://example.com")
        assert ingestor.supports("http://test.org/page")

    def test_supports_html(self, ingestor):
        """Test that HTML files are supported."""
        assert ingestor.supports(Path("test.html"))
        assert ingestor.supports(Path("page.htm"))

    def test_not_supports_other(self, ingestor):
        """Test that other files are not supported."""
        assert not ingestor.supports(Path("test.pdf"))
        assert not ingestor.supports(Path("test.txt"))

    @pytest.mark.asyncio
    async def test_ingest_html_file(self, ingestor, sample_html_file):
        """Test ingesting an HTML file."""
        doc = await ingestor.ingest(sample_html_file)
        assert doc.modality == Modality.WEB
        # Either extract the text or the full HTML depending on extraction libs
        assert len(doc.raw_text) > 0
