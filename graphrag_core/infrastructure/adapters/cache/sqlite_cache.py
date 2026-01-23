"""Cache adapters."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

from graphrag_core.domain.ports.outbound import CachePort

logger = logging.getLogger(__name__)


class NullCache(CachePort):
    """No-op cache that doesn't store anything."""

    async def get(self, key: str) -> Any | None:
        return None

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        pass

    async def delete(self, key: str) -> bool:
        return False

    async def exists(self, key: str) -> bool:
        return False

    async def get_embedding(self, text_hash: str) -> list[float] | None:
        return None

    async def set_embedding(self, text_hash: str, embedding: list[float]) -> None:
        pass

    async def get_ocr(self, image_hash: str) -> str | None:
        return None

    async def set_ocr(self, image_hash: str, text: str) -> None:
        pass

    async def get_asr(self, audio_hash: str) -> str | None:
        return None

    async def set_asr(self, audio_hash: str, text: str) -> None:
        pass

    async def get_web(self, url: str) -> str | None:
        return None

    async def set_web(self, url: str, content: str, ttl: int | None = None) -> None:
        pass

    def close(self) -> None:
        pass


class SqliteCache(CachePort):
    """Adapter for caching using SQLite."""

    def __init__(
        self,
        db_path: Path | str = ".graphrag_cache.db",
        default_ttl: int | None = None,
    ) -> None:
        """Initialize SQLite cache.

        Args:
            db_path: Path to SQLite database file.
            default_ttl: Default TTL in seconds (None = no expiration).
        """
        self._db_path = Path(db_path)
        self._default_ttl = default_ttl
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """Get or create database connection."""
        if self._conn is None:
            self._conn = sqlite3.connect(str(self._db_path))
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def _init_db(self) -> None:
        """Initialize database tables."""
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                expires_at REAL
            );
            CREATE TABLE IF NOT EXISTS embeddings (
                text_hash TEXT PRIMARY KEY,
                embedding TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ocr (
                image_hash TEXT PRIMARY KEY,
                text TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS asr (
                audio_hash TEXT PRIMARY KEY,
                text TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS web (
                url TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                expires_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_cache_expires ON cache(expires_at);
            CREATE INDEX IF NOT EXISTS idx_web_expires ON web(expires_at);
        """)
        conn.commit()
        logger.debug(f"Initialized cache database at {self._db_path}")

    def _cleanup_expired(self) -> None:
        """Remove expired entries."""
        conn = self._get_conn()
        now = time.time()
        conn.execute("DELETE FROM cache WHERE expires_at IS NOT NULL AND expires_at < ?", (now,))
        conn.execute("DELETE FROM web WHERE expires_at IS NOT NULL AND expires_at < ?", (now,))
        conn.commit()

    async def get(self, key: str) -> Any | None:
        """Get a value from cache."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT value, expires_at FROM cache WHERE key = ?",
            (key,)
        ).fetchone()

        if row is None:
            return None

        if row["expires_at"] is not None and row["expires_at"] < time.time():
            conn.execute("DELETE FROM cache WHERE key = ?", (key,))
            conn.commit()
            return None

        return json.loads(row["value"])

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Set a value in cache with optional TTL in seconds."""
        conn = self._get_conn()
        expires_at = None
        if ttl is not None:
            expires_at = time.time() + ttl
        elif self._default_ttl is not None:
            expires_at = time.time() + self._default_ttl

        conn.execute(
            "INSERT OR REPLACE INTO cache (key, value, expires_at) VALUES (?, ?, ?)",
            (key, json.dumps(value), expires_at)
        )
        conn.commit()

    async def delete(self, key: str) -> bool:
        """Delete a value from cache."""
        conn = self._get_conn()
        cursor = conn.execute("DELETE FROM cache WHERE key = ?", (key,))
        conn.commit()
        return cursor.rowcount > 0

    async def exists(self, key: str) -> bool:
        """Check if a key exists in cache."""
        return await self.get(key) is not None

    async def get_embedding(self, text_hash: str) -> list[float] | None:
        """Get cached embedding for text hash."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT embedding FROM embeddings WHERE text_hash = ?",
            (text_hash,)
        ).fetchone()

        if row is None:
            return None
        return json.loads(row["embedding"])

    async def set_embedding(self, text_hash: str, embedding: list[float]) -> None:
        """Cache embedding for text hash."""
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO embeddings (text_hash, embedding) VALUES (?, ?)",
            (text_hash, json.dumps(embedding))
        )
        conn.commit()

    async def get_ocr(self, image_hash: str) -> str | None:
        """Get cached OCR result for image hash."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT text FROM ocr WHERE image_hash = ?",
            (image_hash,)
        ).fetchone()
        return row["text"] if row else None

    async def set_ocr(self, image_hash: str, text: str) -> None:
        """Cache OCR result for image hash."""
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO ocr (image_hash, text) VALUES (?, ?)",
            (image_hash, text)
        )
        conn.commit()

    async def get_asr(self, audio_hash: str) -> str | None:
        """Get cached ASR result for audio hash."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT text FROM asr WHERE audio_hash = ?",
            (audio_hash,)
        ).fetchone()
        return row["text"] if row else None

    async def set_asr(self, audio_hash: str, text: str) -> None:
        """Cache ASR result for audio hash."""
        conn = self._get_conn()
        conn.execute(
            "INSERT OR REPLACE INTO asr (audio_hash, text) VALUES (?, ?)",
            (audio_hash, text)
        )
        conn.commit()

    async def get_web(self, url: str) -> str | None:
        """Get cached web content for URL."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT content, expires_at FROM web WHERE url = ?",
            (url,)
        ).fetchone()

        if row is None:
            return None

        if row["expires_at"] is not None and row["expires_at"] < time.time():
            conn.execute("DELETE FROM web WHERE url = ?", (url,))
            conn.commit()
            return None

        return row["content"]

    async def set_web(self, url: str, content: str, ttl: int | None = None) -> None:
        """Cache web content for URL with optional TTL."""
        conn = self._get_conn()
        expires_at = None
        if ttl is not None:
            expires_at = time.time() + ttl

        conn.execute(
            "INSERT OR REPLACE INTO web (url, content, expires_at) VALUES (?, ?, ?)",
            (url, content, expires_at)
        )
        conn.commit()

    def close(self) -> None:
        """Close database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
