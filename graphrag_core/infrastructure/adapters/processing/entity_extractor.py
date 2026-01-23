"""Entity extractor adapter."""

from __future__ import annotations

import importlib
import importlib.util as importlib_util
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
        stopwords: list[str] | None = None,
        max_tokens: int = 6,
        max_length: int = 60,
        min_length: int = 3,
        allow_digits: bool = False,
        allow_lower_single: bool = False,
    ) -> None:
        """Initialize entity extractor.

        Args:
            model: spaCy model name.
            entity_types: Entity types to extract (None = all).
            stopwords: Case-insensitive substrings to drop.
            max_tokens: Maximum token count for an entity span.
            max_length: Maximum character length for an entity span.
            min_length: Minimum character length for an entity span.
        """
        self._model_name = model
        default_types = {
            "PERSON",
            "ORG",
            "GPE",
            "LOC",
        }
        self._entity_types = set(entity_types) if entity_types else default_types
        self._nlp = None
        self._stopwords = {
            s.lower()
            for s in (
                stopwords
                or [
                    "completion",
                    "translate",
                    "survey",
                    "menu",
                    "shirt",
                    "questions?",
                    "translation",
                    "notify",
                    "help",
                ]
            )
        }
        self._max_tokens = max_tokens
        self._max_length = max_length
        self._min_length = min_length
        self._allow_digits = allow_digits
        self._allow_lower_single = allow_lower_single

    def _get_nlp(self):
        """Lazy load spaCy model."""
        if self._nlp is None:
            try:
                spec = importlib_util.find_spec("spacy")
                if spec is None:
                    raise ImportError("spaCy not installed")

                spacy = importlib.import_module("spacy")
                self._nlp = spacy.load(self._model_name)
                logger.info(f"Loaded spaCy model: {self._model_name}")
            except (ImportError, OSError, Exception) as e:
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
        if nlp is None:
            return []

        doc = nlp(text)

        entities = []
        for ent in doc.ents:
            if ent.label_ not in self._entity_types:
                continue
            if not self._is_span_valid(ent.text):
                continue

            entities.append(
                (
                    ent.text,
                    ent.label_,
                    ent.start_char,
                    ent.end_char,
                )
            )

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
        capitalized_pattern = r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,5}\b"
        for match in re.finditer(capitalized_pattern, text):
            if self._is_span_valid(match.group()):
                entities.append((match.group(), "PERSON", match.start(), match.end()))

        # All caps words (potential acronyms/organizations)
        for match in re.finditer(r"\b[A-Z]{2,}\b", text):
            if match.group() not in {"THE", "AND", "FOR", "BUT", "NOT"}:
                if self._is_span_valid(match.group()):
                    entities.append((match.group(), "ORG", match.start(), match.end()))

        return entities

    def _is_span_valid(self, text: str) -> bool:
        """Apply heuristic filters to reduce noisy entities."""
        span = text.strip()
        if len(span) < self._min_length or len(span) > self._max_length:
            return False

        tokens = span.split()
        if len(tokens) == 0 or len(tokens) > self._max_tokens:
            return False

        if not self._allow_digits and any(char.isdigit() for char in span):
            return False

        if len(tokens) == 1:
            token = tokens[0]
            if token.isupper():
                if len(token) < 2 or len(token) > 12:
                    return False
            else:
                # Single-token entities must be capitalized words (reject lowercase words)
                if not self._allow_lower_single and not token[0].isupper():
                    return False

        lower_span = span.lower()
        if any(stop in lower_span for stop in self._stopwords):
            return False

        # Require at least one alphanumeric character
        if not re.search(r"[a-zA-Z0-9]", span):
            return False

        return True

    async def extract_from_chunks(
        self,
        chunks: list[Chunk],
    ) -> list[tuple[str, str, list[str]]]:
        """Extract entities from chunks with source tracking."""
        canonical_map: dict[str, tuple[str, str, set[str], int]] = {}

        for chunk in chunks:
            entities = await self.extract(chunk.text)

            for name, entity_type, _, _ in entities:
                name_normalized = self._normalize_name(name)
                if not name_normalized or not self._is_span_valid(name_normalized):
                    continue

                canonical_key = self._canonicalize(name_normalized)
                if not canonical_key:
                    continue

                if canonical_key in canonical_map:
                    existing_name, existing_type, chunk_ids, count = canonical_map[canonical_key]
                    chunk_ids.add(str(chunk.id))
                    if len(name_normalized) > len(existing_name):
                        canonical_map[canonical_key] = (
                            name_normalized,
                            existing_type or entity_type,
                            chunk_ids,
                            count + 1,
                        )
                    else:
                        canonical_map[canonical_key] = (
                            existing_name,
                            existing_type or entity_type,
                            chunk_ids,
                            count + 1,
                        )
                else:
                    canonical_map[canonical_key] = (
                        name_normalized,
                        entity_type,
                        {str(chunk.id)},
                        1,
                    )

        results = [
            (canonical_name, etype, list(cids))
            for canonical_name, etype, cids, _ in canonical_map.values()
        ]

        logger.debug(f"Extracted {len(results)} unique entities from {len(chunks)} chunks")
        return results

    @staticmethod
    def _normalize_name(name: str) -> str:
        """Normalize entity name by collapsing whitespace."""
        return " ".join(name.split())

    @staticmethod
    def _canonicalize(name: str) -> str:
        """Generate canonical key for fuzzy deduplication (honorifics, initials, possessives)."""
        cleaned = name.lower().strip()
        for prefix in ("mr.", "mrs.", "ms.", "dr.", "prof.", "@"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip()
        if cleaned.endswith("'s"):
            cleaned = cleaned[:-2]
        cleaned = re.sub(r"\b([a-z])\.\s*", r"\1 ", cleaned)
        return " ".join(cleaned.split())
