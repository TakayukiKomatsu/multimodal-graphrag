"""Graph entities - nodes and edges for knowledge graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NodeType(str, Enum):
    """Graph node types."""

    DOCUMENT = "Document"
    CHUNK = "Chunk"
    TOPIC = "Topic"
    ENTITY = "Entity"


class EdgeType(str, Enum):
    """Graph edge types."""

    CONTAINS = "CONTAINS"  # Document -> Chunk
    HAS_TOPIC = "HAS_TOPIC"  # Chunk -> Topic
    SIMILAR_TO = "SIMILAR_TO"  # Chunk -> Chunk
    MENTIONS = "MENTIONS"  # Chunk -> Entity
    CO_OCCURS = "CO_OCCURS"  # Entity -> Entity
    ABOUT = "ABOUT"  # Topic -> Entity
    NEXT = "NEXT"  # Chunk -> Chunk (sequential)


@dataclass
class GraphNode:
    """Represents a node in the knowledge graph."""

    id: str
    node_type: NodeType
    label: str
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "type": self.node_type.value,
            "label": self.label,
            "properties": self.properties,
        }


@dataclass
class GraphEdge:
    """Represents an edge in the knowledge graph."""

    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "source": self.source_id,
            "target": self.target_id,
            "type": self.edge_type.value,
            "weight": self.weight,
            "properties": self.properties,
        }
