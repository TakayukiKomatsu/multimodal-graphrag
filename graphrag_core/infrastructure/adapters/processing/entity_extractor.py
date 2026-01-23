"""Entity extractor adapter."""

from __future__ import annotations

import logging
import re
from collections import defaultdict

from graphrag_core.domain.entities import Chunk
from graphrag_core.domain.ports.outbound import EntityExtractorPort

logger = logging.getLogger(__name__)


class SpacyEntityExtractor(EntityExtractorPort):
    """Adapter for entity extraction using spaCy."""

    def __init__(
        self,
        model: str = "en_core_web_sm",
        entity_types: list[str] | None = None,
    ) -> None:
        """Initialize entity extractor.

        Args:
            model: spaCy model name.
            entity_types: Entity types to extract (None = all).
        """
        self._model_name = model
        self._entity_types = set(entity_types) if entity_types else None
        self._nlp = None

    def _get_nlp(self):
        """Lazy load spaCy model."""
        if self._nlp is None:
            try:
                import spacy
                self._nlp = spacy.load(self._model_name)
                logger.info(f"Loaded spaCy model: {self._model_name}")
            except (ImportError, OSError) as e:
                logger.warning(f"spaCy not available: {e}")
        return self._nlp

    async def extract(self, text: str) -> list[tuple[str, str, int, int]]:
        """Extract entities from text."""
        nlp = self._get_nlp()
        if nlp:
            return self._extract_with_spacy(text)
        else:
            return self._extract_with_regex(text)

    def _extract_with_spacy(self, text: str) -> list[tuple[str, str, int, int]]:
        """Extract entities using spaCy."""
        nlp = self._get_nlp()
        doc = nlp(text)

        entities = []
        for ent in doc.ents:
            if self._entity_types is None or ent.label_ in self._entity_types:
                entities.append((
                    ent.text,
                    ent.label_,
                    ent.start_char,
                    ent.end_char,
                ))

        return entities

    def _extract_with_regex(self, text: str) -> list[tuple[str, str, int, int]]:
        """Fallback entity extraction using regex patterns."""
        entities = []

        # Email pattern
        for match in re.finditer(r"\b[\w.-]+@[\w.-]+\.\w+\b", text):
            entities.append((match.group(), "EMAIL", match.start(), match.end()))

        # URL pattern
        for match in re.finditer(r"https?://\S+", text):
            entities.append((match.group(), "URL", match.start(), match.end()))

        # Date patterns
        date_pattern = r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b"
        for match in re.finditer(date_pattern, text, re.IGNORECASE):
            entities.append((match.group(), "DATE", match.start(), match.end()))

        # Money pattern
        for match in re.finditer(r"\$[\d,]+(?:\.\d{2})?", text):
            entities.append((match.group(), "MONEY", match.start(), match.end()))

        # Capitalized phrases (potential names/organizations)
        for match in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", text):
            entities.append((match.group(), "PERSON", match.start(), match.end()))

        # All caps words (potential acronyms/organizations)
        for match in re.finditer(r"\b[A-Z]{2,}\b", text):
            if match.group() not in {"THE", "AND", "FOR", "BUT", "NOT"}:
                entities.append((match.group(), "ORG", match.start(), match.end()))

        return entities

    async def extract_from_chunks(
        self,
        chunks: list[Chunk],
    ) -> list[tuple[str, str, list[str]]]:
        """Extract entities from chunks with source tracking."""
        # Map entity -> (type, chunk_ids)
        entity_map: dict[str, tuple[str, set[str]]] = defaultdict(lambda: ("", set()))

        for chunk in chunks:
            entities = await self.extract(chunk.text)

            for name, entity_type, _, _ in entities:
                # Normalize entity name
                name_normalized = name.strip()
                if not name_normalized:
                    continue

                existing_type, chunk_ids = entity_map[name_normalized]
                # Keep most specific type if different
                if not existing_type:
                    entity_map[name_normalized] = (entity_type, chunk_ids)
                chunk_ids.add(str(chunk.id))

        # Convert to result format
        results = [
            (name, etype, list(cids))
            for name, (etype, cids) in entity_map.items()
        ]

        logger.debug(f"Extracted {len(results)} unique entities from {len(chunks)} chunks")
        return results
