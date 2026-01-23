"""Topic entity - represents a topic cluster."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Topic:
    """Represents a topic cluster."""

    id: str = ""
    label: str = ""
    keywords: list[str] = field(default_factory=list)
    chunk_count: int = 0
    representative_text: str = ""
    centroid: list[float] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": str(self.id),
            "label": self.label,
            "keywords": self.keywords,
            "chunk_count": self.chunk_count,
            "chunk_ids": self.chunk_ids,
        }
