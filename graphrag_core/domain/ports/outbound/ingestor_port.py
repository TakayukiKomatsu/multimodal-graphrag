"""Ingestor port - interface for document ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document


class IngestorPort(ABC):
    """Port for document ingestion from various sources."""

    @abstractmethod
    def supports(self, source: str | Path) -> bool:
        """Check if this ingestor supports the given source."""
        ...

    @abstractmethod
    async def ingest(self, source: str | Path) -> Document:
        """Ingest a document from the source.

        Args:
            source: File path or URL to ingest.

        Returns:
            Ingested document with raw text extracted.

        Raises:
            IngestError: If ingestion fails.
        """
        ...


class TextIngestorPort(IngestorPort):
    """Port for plain text file ingestion."""

    pass


class PdfIngestorPort(IngestorPort):
    """Port for PDF file ingestion."""

    @abstractmethod
    async def ingest_with_ocr(self, source: Path, ocr_enabled: bool = True) -> Document:
        """Ingest PDF with optional OCR for scanned pages."""
        ...


class ImageIngestorPort(IngestorPort):
    """Port for image ingestion with OCR."""

    @abstractmethod
    async def ingest_with_ocr(self, source: Path) -> Document:
        """Ingest image and extract text via OCR."""
        ...


class AudioIngestorPort(IngestorPort):
    """Port for audio ingestion with ASR."""

    @abstractmethod
    async def ingest_with_asr(self, source: Path) -> Document:
        """Ingest audio and transcribe via ASR."""
        ...


class WebIngestorPort(IngestorPort):
    """Port for web page ingestion."""

    @abstractmethod
    async def ingest_url(self, url: str) -> Document:
        """Ingest a single web page."""
        ...


class CrawlerPort(ABC):
    """Port for web crawling."""

    @abstractmethod
    async def crawl(
        self,
        seed_url: str,
        max_depth: int = 2,
        max_pages: int = 50,
        same_domain_only: bool = True,
        respect_robots: bool = True,
        include_pattern: str | None = None,
        exclude_pattern: str | None = None,
    ) -> list[Document]:
        """Crawl from seed URL and return discovered documents.

        Args:
            seed_url: Starting URL for crawl.
            max_depth: Maximum link depth to follow.
            max_pages: Maximum number of pages to crawl.
            same_domain_only: Only crawl within same domain.
            respect_robots: Respect robots.txt directives.
            include_pattern: Regex pattern for URLs to include.
            exclude_pattern: Regex pattern for URLs to exclude.

        Returns:
            List of ingested documents from crawled pages.
        """
        ...
