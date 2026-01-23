"""Chunk entity - represents a text chunk from a document."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from .enums import Modality


@dataclass
class SourcePointer:
    """Pointer to source location within a document."""

    page: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    url: str | None = None
    section: str | None = None
    start_char: int | None = None
    end_char: int | None = None


@dataclass
class Chunk:
    """Represents a chunk of text from a document."""

    id: UUID = field(default_factory=uuid4)
    document_id: UUID = field(default_factory=uuid4)
    modality: Modality = Modality.TEXT
    raw_text: str = ""
    cleaned_text: str = ""
    embedding: list[float] = field(default_factory=list)
    topic_id: str | None = None
    topic_label: str | None = None
    topic_keywords: list[str] = field(default_factory=list)
    topic_confidence: float = 0.0
    source_pointer: SourcePointer = field(default_factory=SourcePointer)
    sequence_index: int = 0

    @property
    def text(self) -> str:
        """Get the best available text (cleaned or raw)."""
        return self.cleaned_text or self.raw_text

    @property
    def has_embedding(self) -> bool:
        """Check if chunk has an embedding."""
        return len(self.embedding) > 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": str(self.id),
            "document_id": str(self.document_id),
            "modality": self.modality.value,
            "raw_text": self.raw_text,
            "cleaned_text": self.cleaned_text,
            "embedding": self.embedding,
            "topic_id": self.topic_id,
            "topic_label": self.topic_label,
            "topic_keywords": self.topic_keywords,
            "topic_confidence": self.topic_confidence,
            "sequence_index": self.sequence_index,
            "source_pointer": {
                "page": self.source_pointer.page,
                "start_time": self.source_pointer.start_time,
                "end_time": self.source_pointer.end_time,
                "url": self.source_pointer.url,
                "section": self.source_pointer.section,
            },
        }
