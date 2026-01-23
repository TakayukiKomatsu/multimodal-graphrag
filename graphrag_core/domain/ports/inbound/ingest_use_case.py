"""Ingest use case port - interface for document ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document


@dataclass
class IngestFilesCommand:
    """Command for ingesting files."""

    paths: list[Path]
    no_ocr: bool = False
    no_asr: bool = False


@dataclass
class IngestUrlsCommand:
    """Command for ingesting URLs."""

    urls: list[str] | None = None
    urls_file: Path | None = None
    seed_url: str | None = None
    crawl: bool = False
    max_depth: int = 2
    max_pages: int = 50
    same_domain_only: bool = True
    respect_robots: bool = True
    user_agent: str = "GraphRAG-Crawler/1.0"
    include_pattern: str | None = None
    exclude_pattern: str | None = None


@dataclass
class IngestResult:
    """Result of ingestion."""

    documents: list[Document]
    errors: list[str]


class IngestUseCase(ABC):
    """Port for document ingestion use case."""

    @abstractmethod
    async def ingest_files(self, command: IngestFilesCommand) -> IngestResult:
        """Ingest documents from file paths.

        Args:
            command: Ingest files command.

        Returns:
            Ingest result with documents and errors.
        """
        ...

    @abstractmethod
    async def ingest_urls(self, command: IngestUrlsCommand) -> IngestResult:
        """Ingest documents from URLs.

        Args:
            command: Ingest URLs command.

        Returns:
            Ingest result with documents and errors.
        """
        ...
