"""Cache port - interface for caching operations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class CachePort(ABC):
    """Port for caching operations."""

    @abstractmethod
    async def get(self, key: str) -> Any | None:
        """Get a value from cache."""
        ...

    @abstractmethod
    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Set a value in cache with optional TTL in seconds."""
        ...

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete a value from cache."""
        ...

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check if a key exists in cache."""
        ...

    @abstractmethod
    async def get_embedding(self, text_hash: str) -> list[float] | None:
        """Get cached embedding for text hash."""
        ...

    @abstractmethod
    async def set_embedding(self, text_hash: str, embedding: list[float]) -> None:
        """Cache embedding for text hash."""
        ...

    @abstractmethod
    async def get_ocr(self, image_hash: str) -> str | None:
        """Get cached OCR result for image hash."""
        ...

    @abstractmethod
    async def set_ocr(self, image_hash: str, text: str) -> None:
        """Cache OCR result for image hash."""
        ...

    @abstractmethod
    async def get_asr(self, audio_hash: str) -> str | None:
        """Get cached ASR result for audio hash."""
        ...

    @abstractmethod
    async def set_asr(self, audio_hash: str, text: str) -> None:
        """Cache ASR result for audio hash."""
        ...

    @abstractmethod
    async def get_web(self, url: str) -> str | None:
        """Get cached web content for URL."""
        ...

    @abstractmethod
    async def set_web(self, url: str, content: str, ttl: int | None = None) -> None:
        """Cache web content for URL with optional TTL."""
        ...
