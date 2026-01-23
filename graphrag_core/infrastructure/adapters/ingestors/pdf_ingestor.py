"""PDF file ingestor adapter."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from graphrag_core.domain.entities import Document, Modality
from graphrag_core.domain.ports.outbound import PdfIngestorPort

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import CachePort

logger = logging.getLogger(__name__)


class PdfIngestor(PdfIngestorPort):
    """Adapter for ingesting PDF files."""

    def __init__(self, cache: CachePort | None = None) -> None:
        """Initialize PDF ingestor.

        Args:
            cache: Optional cache for OCR results.
        """
        self._cache = cache
        self._pdfplumber = None
        self._pypdf = None

    def _get_pdfplumber(self):
        """Lazy load pdfplumber."""
        if self._pdfplumber is None:
            try:
                import pdfplumber
                self._pdfplumber = pdfplumber
            except ImportError:
                logger.warning("pdfplumber not available")
        return self._pdfplumber

    def _get_pypdf(self):
        """Lazy load pypdf."""
        if self._pypdf is None:
            try:
                from pypdf import PdfReader
                self._pypdf = PdfReader
            except ImportError:
                logger.warning("pypdf not available")
        return self._pypdf

    def supports(self, source: str | Path) -> bool:
        """Check if this ingestor supports the given source."""
        if isinstance(source, str):
            source = Path(source)
        return source.suffix.lower() == ".pdf"

    async def ingest(self, source: str | Path) -> Document:
        """Ingest a PDF file."""
        return await self.ingest_with_ocr(Path(source), ocr_enabled=False)

    async def ingest_with_ocr(self, source: Path, ocr_enabled: bool = True) -> Document:
        """Ingest PDF with optional OCR for scanned pages."""
        logger.debug(f"Ingesting PDF: {source}")

        text_parts: list[str] = []

        # Try pdfplumber first (better for complex layouts)
        pdfplumber = self._get_pdfplumber()
        if pdfplumber:
            try:
                with pdfplumber.open(source) as pdf:
                    for page in pdf.pages:
                        page_text = page.extract_text() or ""
                        text_parts.append(page_text)
            except Exception as e:
                logger.warning(f"pdfplumber failed: {e}, trying pypdf")
                text_parts = []

        # Fall back to pypdf
        if not text_parts:
            PdfReader = self._get_pypdf()
            if PdfReader:
                try:
                    reader = PdfReader(source)
                    for page in reader.pages:
                        page_text = page.extract_text() or ""
                        text_parts.append(page_text)
                except Exception as e:
                    logger.error(f"pypdf failed: {e}")

        # If no text extracted and OCR enabled, could use OCR
        # (simplified - in practice would call image ingestor)
        if not any(text_parts) and ocr_enabled:
            logger.info(f"No text extracted from {source}, OCR would be needed")

        raw_text = "\n\n".join(text_parts)

        return Document(
            source_path=str(source),
            modality=Modality.PDF,
            raw_text=raw_text,
        )
