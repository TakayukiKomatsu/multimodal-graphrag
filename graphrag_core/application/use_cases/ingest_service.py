"""Ingest use case implementation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from graphrag_core.domain.entities import Document, Modality
from graphrag_core.domain.ports.inbound import (
    IngestUseCase,
    IngestFilesCommand,
    IngestUrlsCommand,
    IngestResult,
)

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import (
        IngestorPort,
        CrawlerPort,
        CachePort,
    )

logger = logging.getLogger(__name__)


class IngestService(IngestUseCase):
    """Service implementation for document ingestion."""

    def __init__(
        self,
        ingestors: dict[str, IngestorPort],
        crawler: CrawlerPort | None = None,
        cache: CachePort | None = None,
    ) -> None:
        """Initialize ingest service.

        Args:
            ingestors: Dict mapping modality to ingestor port.
            crawler: Optional crawler for web crawling.
            cache: Optional cache for web content.
        """
        self._ingestors = ingestors
        self._crawler = crawler
        self._cache = cache

    def _get_ingestor(self, source: str | Path) -> IngestorPort | None:
        """Get appropriate ingestor for source."""
        for ingestor in self._ingestors.values():
            if ingestor.supports(source):
                return ingestor
        return None

    def _detect_modality(self, path: Path) -> Modality:
        """Detect modality from file extension."""
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md", ".rst", ".csv", ".json"}:
            return Modality.TEXT
        if suffix == ".pdf":
            return Modality.PDF
        if suffix in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp"}:
            return Modality.IMAGE
        if suffix in {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}:
            return Modality.AUDIO
        if suffix in {".html", ".htm"}:
            return Modality.WEB
        return Modality.TEXT

    async def ingest_files(self, command: IngestFilesCommand) -> IngestResult:
        """Ingest documents from file paths."""
        documents: list[Document] = []
        errors: list[str] = []

        for path in command.paths:
            try:
                if not path.exists():
                    errors.append(f"File not found: {path}")
                    continue

                if path.is_dir():
                    # Recursively get all files
                    for file_path in path.rglob("*"):
                        if file_path.is_file():
                            doc = await self._ingest_file(
                                file_path,
                                no_ocr=command.no_ocr,
                                no_asr=command.no_asr,
                            )
                            if doc:
                                documents.append(doc)
                else:
                    doc = await self._ingest_file(
                        path,
                        no_ocr=command.no_ocr,
                        no_asr=command.no_asr,
                    )
                    if doc:
                        documents.append(doc)
            except Exception as e:
                logger.exception(f"Error ingesting {path}")
                errors.append(f"Error ingesting {path}: {e}")

        return IngestResult(documents=documents, errors=errors)

    async def _ingest_file(
        self,
        path: Path,
        no_ocr: bool = False,
        no_asr: bool = False,
    ) -> Document | None:
        """Ingest a single file."""
        ingestor = self._get_ingestor(path)
        if not ingestor:
            logger.warning(f"No ingestor found for {path}")
            return None

        modality = self._detect_modality(path)

        # Handle special cases for OCR and ASR
        if modality == Modality.IMAGE and no_ocr:
            logger.info(f"Skipping OCR for {path}")
            return Document(
                source_path=str(path),
                modality=modality,
                raw_text="",
            )

        if modality == Modality.AUDIO and no_asr:
            logger.info(f"Skipping ASR for {path}")
            return Document(
                source_path=str(path),
                modality=modality,
                raw_text="",
            )

        return await ingestor.ingest(path)

    async def ingest_urls(self, command: IngestUrlsCommand) -> IngestResult:
        """Ingest documents from URLs."""
        documents: list[Document] = []
        errors: list[str] = []

        # Collect URLs from various sources
        urls: list[str] = []

        if command.urls:
            urls.extend(command.urls)

        if command.urls_file and command.urls_file.exists():
            try:
                content = command.urls_file.read_text()
                urls.extend(line.strip() for line in content.splitlines() if line.strip())
            except Exception as e:
                errors.append(f"Error reading URLs file: {e}")

        # Handle crawling
        if command.crawl and command.seed_url and self._crawler:
            try:
                crawled_docs = await self._crawler.crawl(
                    seed_url=command.seed_url,
                    max_depth=command.max_depth,
                    max_pages=command.max_pages,
                    same_domain_only=command.same_domain_only,
                    respect_robots=command.respect_robots,
                    include_pattern=command.include_pattern,
                    exclude_pattern=command.exclude_pattern,
                )
                documents.extend(crawled_docs)
            except Exception as e:
                logger.exception(f"Error crawling {command.seed_url}")
                errors.append(f"Error crawling {command.seed_url}: {e}")
        elif command.seed_url:
            urls.append(command.seed_url)

        # Ingest individual URLs
        web_ingestor = self._ingestors.get("web")
        if web_ingestor:
            for url in urls:
                try:
                    # Check cache first
                    if self._cache:
                        cached = await self._cache.get_web(url)
                        if cached:
                            documents.append(Document(
                                source_path=url,
                                modality=Modality.WEB,
                                raw_text=cached,
                            ))
                            continue

                    doc = await web_ingestor.ingest(url)
                    documents.append(doc)

                    # Cache the result
                    if self._cache and doc.raw_text:
                        await self._cache.set_web(url, doc.raw_text)
                except Exception as e:
                    logger.exception(f"Error ingesting URL {url}")
                    errors.append(f"Error ingesting URL {url}: {e}")
        else:
            errors.append("No web ingestor configured")

        return IngestResult(documents=documents, errors=errors)
