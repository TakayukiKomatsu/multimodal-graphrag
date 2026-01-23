"""Enrich use case implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from uuid import uuid4

from graphrag_core.domain.entities import Entity, EntityType, GraphEdge
from graphrag_core.domain.ports.inbound import (
    EnrichUseCase,
    EnrichCommand,
    EnrichResult,
)

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import (
        EntityExtractorPort,
        EdgeBuilderPort,
    )

logger = logging.getLogger(__name__)


class EnrichService(EnrichUseCase):
    """Service implementation for data enrichment."""

    def __init__(
        self,
        entity_extractor: EntityExtractorPort,
        edge_builder: EdgeBuilderPort | None = None,
    ) -> None:
        """Initialize enrich service.

        Args:
            entity_extractor: Port for entity extraction.
            edge_builder: Optional port for building semantic edges.
        """
        self._entity_extractor = entity_extractor
        self._edge_builder = edge_builder

    async def enrich(self, command: EnrichCommand) -> EnrichResult:
        """Enrich data with entities and graph edges."""
        errors: list[str] = []
        entities: list[Entity] = []
        edges: list[GraphEdge] = []

        # Step 1: Extract entities from chunks
        logger.info(f"Extracting entities from {len(command.chunks)} chunks")
        try:
            extracted = await self._entity_extractor.extract_from_chunks(command.chunks)

            # Convert to Entity objects, deduplicating by name
            entity_map: dict[str, Entity] = {}
            for name, entity_type, chunk_ids in extracted:
                if name in entity_map:
                    # Merge chunk references
                    existing = entity_map[name]
                    existing.chunk_ids.extend(chunk_ids)
                else:
                    # Create new entity
                    try:
                        etype = EntityType(entity_type.upper())
                    except ValueError:
                        etype = EntityType.UNKNOWN

                    entity_map[name] = Entity(
                        id=uuid4(),
                        name=name,
                        entity_type=etype,
                        chunk_ids=list(chunk_ids),
                    )

            entities = list(entity_map.values())
            logger.info(f"Extracted {len(entities)} unique entities")

        except Exception as e:
            logger.exception("Error extracting entities")
            errors.append(f"Error extracting entities: {e}")

        # Step 2: Build semantic edges if enabled
        if command.build_edges and self._edge_builder and entities:
            logger.info("Building semantic edges")
            try:
                edges = await self._edge_builder.build_edges(
                    entities=entities,
                    chunks=command.chunks,
                    topk=command.topk_similarity,
                )
                logger.info(f"Built {len(edges)} edges")
            except Exception as e:
                logger.exception("Error building edges")
                errors.append(f"Error building edges: {e}")

        return EnrichResult(
            entities=entities,
            edges=edges,
            errors=errors,
        )
