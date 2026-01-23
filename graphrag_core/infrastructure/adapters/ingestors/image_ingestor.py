"""Image ingestor adapter with OCR."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from graphrag_core.domain.entities import Document, Modality
from graphrag_core.domain.ports.outbound import ImageIngestorPort

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import CachePort

logger = logging.getLogger(__name__)


class ImageIngestor(ImageIngestorPort):
    """Adapter for ingesting images with OCR."""

    SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp"}

    def __init__(self, cache: CachePort | None = None) -> None:
        """Initialize image ingestor.

        Args:
            cache: Optional cache for OCR results.
        """
        self._cache = cache
        self._pytesseract = None

    def _get_pytesseract(self):
        """Lazy load pytesseract."""
        if self._pytesseract is None:
            try:
                import pytesseract
                self._pytesseract = pytesseract
            except ImportError:
                logger.warning("pytesseract not available")
        return self._pytesseract

    def supports(self, source: str | Path) -> bool:
        """Check if this ingestor supports the given source."""
        if isinstance(source, str):
            source = Path(source)
        return source.suffix.lower() in self.SUPPORTED_EXTENSIONS

    async def ingest(self, source: str | Path) -> Document:
        """Ingest an image file with OCR."""
        return await self.ingest_with_ocr(Path(source))

    async def ingest_with_ocr(self, source: Path) -> Document:
        """Ingest image and extract text via OCR."""
        logger.debug(f"Ingesting image with OCR: {source}")

        # Check cache first
        if self._cache:
            image_hash = self._hash_file(source)
            cached = await self._cache.get_ocr(image_hash)
            if cached:
                logger.debug(f"Using cached OCR result for {source}")
                return Document(
                    source_path=str(source),
                    modality=Modality.IMAGE,
                    raw_text=cached,
                )

        # Perform OCR
        text = ""
        pytesseract = self._get_pytesseract()
        if pytesseract:
            try:
                from PIL import Image
                img = Image.open(source)
                text = pytesseract.image_to_string(img)
            except Exception as e:
                logger.error(f"OCR failed for {source}: {e}")
        else:
            logger.warning("OCR not available (pytesseract not installed)")

        # Cache result
        if self._cache and text:
            image_hash = self._hash_file(source)
            await self._cache.set_ocr(image_hash, text)

        return Document(
            source_path=str(source),
            modality=Modality.IMAGE,
            raw_text=text,
        )

    def _hash_file(self, path: Path) -> str:
        """Generate hash of file contents."""
        return hashlib.sha256(path.read_bytes()).hexdigest()
