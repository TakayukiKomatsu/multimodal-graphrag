"""Entity - represents an extracted named entity."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import UUID, uuid4


class EntityType(str, Enum):
    """Entity types for extraction."""

    PERSON = "PERSON"
    ORG = "ORG"
    LOCATION = "LOCATION"
    WORK = "WORK"
    PRODUCT = "PRODUCT"
    DATE = "DATE"
    TOPIC = "TOPIC"
    UNKNOWN = "UNKNOWN"


@dataclass
class Entity:
    """Represents an extracted named entity."""

    id: UUID = field(default_factory=uuid4)
    name: str = ""
    normalized_name: str = ""
    entity_type: EntityType = EntityType.UNKNOWN
    confidence: float = 1.0
    aliases: list[str] = field(default_factory=list)
    occurrences_count: int = 1
    chunk_ids: list[UUID] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Normalize name if not set."""
        if not self.normalized_name and self.name:
            self.normalized_name = self._normalize(self.name)

    @staticmethod
    def _normalize(name: str) -> str:
        """Normalize entity name."""
        return " ".join(name.lower().strip().split())

    def merge_with(self, other: Entity) -> None:
        """Merge another entity into this one."""
        if other.name not in self.aliases and other.name != self.name:
            self.aliases.append(other.name)
        self.aliases.extend(a for a in other.aliases if a not in self.aliases)
        self.occurrences_count += other.occurrences_count
        self.chunk_ids.extend(cid for cid in other.chunk_ids if cid not in self.chunk_ids)
        self.confidence = max(self.confidence, other.confidence)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": str(self.id),
            "name": self.name,
            "normalized_name": self.normalized_name,
            "entity_type": self.entity_type.value,
            "confidence": self.confidence,
            "aliases": self.aliases,
            "occurrences_count": self.occurrences_count,
            "chunk_ids": [str(cid) for cid in self.chunk_ids],
        }
