"""Document entity - represents a source document."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from .enums import Modality


@dataclass
class WebMetadata:
    """Metadata specific to web content."""

    url: str
    fetched_at: datetime
    status_code: int
    etag: str | None = None
    last_modified: str | None = None
    title: str | None = None
    description: str | None = None


@dataclass
class DocumentMetadata:
    """Document metadata container."""

    filename: str | None = None
    extension: str | None = None
    char_count: int = 0
    line_count: int = 0
    page_count: int | None = None
    duration_seconds: float | None = None
    language: str | None = None
    headers: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    """Represents a source document in the system."""

    id: UUID = field(default_factory=uuid4)
    source_path: str = ""
    modality: Modality = Modality.TEXT
    raw_text: str = ""
    cleaned_text: str = ""
    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)
    web_metadata: WebMetadata | None = None
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": str(self.id),
            "source_path": self.source_path,
            "modality": self.modality.value,
            "char_count": len(self.raw_text),
            "created_at": self.created_at.isoformat(),
            "metadata": {
                "filename": self.metadata.filename,
                "extension": self.metadata.extension,
                "page_count": self.metadata.page_count,
                "language": self.metadata.language,
            },
        }

    @property
    def text(self) -> str:
        """Get the best available text (cleaned or raw)."""
        return self.cleaned_text or self.raw_text
