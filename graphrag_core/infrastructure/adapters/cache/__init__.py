"""Cache adapters."""

from __future__ import annotations

from .sqlite_cache import SqliteCache, NullCache

__all__ = [
    "SqliteCache",
    "NullCache",
]
