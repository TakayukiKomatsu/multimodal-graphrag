"""Text file ingestor adapter."""

from __future__ import annotations

import logging
from pathlib import Path

from graphrag_core.domain.entities import Document, Modality
from graphrag_core.domain.ports.outbound import TextIngestorPort

logger = logging.getLogger(__name__)


class TextIngestor(TextIngestorPort):
    """Adapter for ingesting plain text files."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst", ".csv", ".json", ".xml", ".yaml", ".yml"}

    def supports(self, source: str | Path) -> bool:
        """Check if this ingestor supports the given source."""
        if isinstance(source, str):
            source = Path(source)
        return source.suffix.lower() in self.SUPPORTED_EXTENSIONS

    async def ingest(self, source: str | Path) -> Document:
        """Ingest a text file."""
        if isinstance(source, str):
            source = Path(source)

        logger.debug(f"Ingesting text file: {source}")

        text = source.read_text(encoding="utf-8", errors="replace")

        return Document(
            source_path=str(source),
            modality=Modality.TEXT,
            raw_text=text,
        )
