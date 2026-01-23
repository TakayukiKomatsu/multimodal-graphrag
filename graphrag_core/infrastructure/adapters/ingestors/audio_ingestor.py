"""Audio ingestor adapter with ASR."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from graphrag_core.domain.entities import Document, Modality
from graphrag_core.domain.ports.outbound import AudioIngestorPort

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import CachePort

logger = logging.getLogger(__name__)


class AudioIngestor(AudioIngestorPort):
    """Adapter for ingesting audio files with ASR."""

    SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac"}

    def __init__(
        self,
        cache: CachePort | None = None,
        model: str = "base",
    ) -> None:
        """Initialize audio ingestor.

        Args:
            cache: Optional cache for ASR results.
            model: Whisper model size to use.
        """
        self._cache = cache
        self._model_name = model
        self._whisper = None
        self._model = None

    def _get_whisper(self):
        """Lazy load whisper."""
        if self._whisper is None:
            try:
                import whisper
                self._whisper = whisper
            except ImportError:
                logger.warning("whisper not available")
        return self._whisper

    def _get_model(self):
        """Get or load whisper model."""
        if self._model is None:
            whisper = self._get_whisper()
            if whisper:
                try:
                    self._model = whisper.load_model(self._model_name)
                except Exception as e:
                    logger.error(f"Failed to load whisper model: {e}")
        return self._model

    def supports(self, source: str | Path) -> bool:
        """Check if this ingestor supports the given source."""
        if isinstance(source, str):
            source = Path(source)
        return source.suffix.lower() in self.SUPPORTED_EXTENSIONS

    async def ingest(self, source: str | Path) -> Document:
        """Ingest an audio file with ASR."""
        return await self.ingest_with_asr(Path(source))

    async def ingest_with_asr(self, source: Path) -> Document:
        """Ingest audio and transcribe via ASR."""
        logger.debug(f"Ingesting audio with ASR: {source}")

        # Check cache first
        if self._cache:
            audio_hash = self._hash_file(source)
            cached = await self._cache.get_asr(audio_hash)
            if cached:
                logger.debug(f"Using cached ASR result for {source}")
                return Document(
                    source_path=str(source),
                    modality=Modality.AUDIO,
                    raw_text=cached,
                )

        # Perform ASR
        text = ""
        model = self._get_model()
        if model:
            try:
                result = model.transcribe(str(source))
                text = result.get("text", "")
            except Exception as e:
                logger.error(f"ASR failed for {source}: {e}")
        else:
            logger.warning("ASR not available (whisper not installed)")

        # Cache result
        if self._cache and text:
            audio_hash = self._hash_file(source)
            await self._cache.set_asr(audio_hash, text)

        return Document(
            source_path=str(source),
            modality=Modality.AUDIO,
            raw_text=text,
        )

    def _hash_file(self, path: Path) -> str:
        """Generate hash of file contents."""
        return hashlib.sha256(path.read_bytes()).hexdigest()
