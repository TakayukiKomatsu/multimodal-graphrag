from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional


@dataclass
class CleanerSettings:
    remove_boilerplate: bool = True
    drop_short_blocks: bool = True
    boilerplate_patterns: Optional[list[str]] = None


@dataclass
class EntitySettings:
    allowed_types: list[str] = field(default_factory=lambda: ["PERSON", "ORG", "GPE", "LOC"])
    stopwords: Optional[list[str]] = None
    allow_digits: bool = False
    allow_lower_single: bool = False
    max_tokens: int = 6
    max_length: int = 60
    min_length: int = 3


@dataclass
class EdgeSettings:
    similarity_threshold: float = 0.65


@dataclass
class TopicSettings:
    enable_topics: bool = True


@dataclass
class PipelineSettings:
    cleaner: CleanerSettings = field(default_factory=CleanerSettings)
    entities: EntitySettings = field(default_factory=EntitySettings)
    edges: EdgeSettings = field(default_factory=EdgeSettings)
    topics: TopicSettings = field(default_factory=TopicSettings)


def _merge_list(
    base: Optional[list[str]], override: Optional[Iterable[str]]
) -> Optional[list[str]]:
    if override is None:
        return base
    return list(override)


def get_mode_settings(
    mode: str | None = "balanced",
    *,
    remove_boilerplate: Optional[bool] = None,
    drop_short_blocks: Optional[bool] = None,
    entity_types: Optional[Iterable[str]] = None,
    allow_digits: Optional[bool] = None,
    allow_lower_single: Optional[bool] = None,
    edge_similarity_threshold: Optional[float] = None,
) -> PipelineSettings:
    """Resolve preset settings with optional overrides."""

    presets: dict[str, PipelineSettings] = {
        "strict": PipelineSettings(
            cleaner=CleanerSettings(remove_boilerplate=True, drop_short_blocks=True),
            entities=EntitySettings(
                allowed_types=["PERSON", "ORG", "GPE", "LOC"],
                allow_digits=False,
                allow_lower_single=False,
            ),
            edges=EdgeSettings(similarity_threshold=0.75),
        ),
        "balanced": PipelineSettings(
            cleaner=CleanerSettings(remove_boilerplate=True, drop_short_blocks=True),
            entities=EntitySettings(
                allowed_types=["PERSON", "ORG", "GPE", "LOC"],
                allow_digits=False,
                allow_lower_single=False,
            ),
            edges=EdgeSettings(similarity_threshold=0.65),
        ),
        "permissive": PipelineSettings(
            cleaner=CleanerSettings(remove_boilerplate=False, drop_short_blocks=False),
            entities=EntitySettings(
                allowed_types=["PERSON", "ORG", "GPE", "LOC", "PRODUCT", "EVENT"],
                allow_digits=True,
                allow_lower_single=True,
            ),
            edges=EdgeSettings(similarity_threshold=0.6),
        ),
    }

    resolved = presets.get((mode or "balanced").lower(), presets["balanced"])

    if remove_boilerplate is not None:
        resolved.cleaner.remove_boilerplate = remove_boilerplate
    if drop_short_blocks is not None:
        resolved.cleaner.drop_short_blocks = drop_short_blocks
    resolved.entities.allowed_types = (
        _merge_list(resolved.entities.allowed_types, entity_types)
        or resolved.entities.allowed_types
    )
    if allow_digits is not None:
        resolved.entities.allow_digits = allow_digits
    if allow_lower_single is not None:
        resolved.entities.allow_lower_single = allow_lower_single
    if edge_similarity_threshold is not None:
        resolved.edges.similarity_threshold = edge_similarity_threshold

    return resolved
