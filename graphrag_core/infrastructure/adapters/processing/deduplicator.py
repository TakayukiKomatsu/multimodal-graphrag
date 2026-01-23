"""Near-duplicate detection using shingle hashing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class DedupResult:
    """Deduplication result."""

    unique: list[Any]
    duplicates: list[tuple[Any, str]]


class ShingleDeduplicator:
    """Detect near-duplicates using shingle (n-gram) hashing with Jaccard similarity."""

    def __init__(
        self,
        shingle_size: int = 5,
        similarity_threshold: float = 0.8,
        num_hashes: int = 128,
    ) -> None:
        self._shingle_size = shingle_size
        self._threshold = similarity_threshold
        self._num_hashes = num_hashes

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def _get_shingles(self, tokens: list[str]) -> set[str]:
        if len(tokens) < self._shingle_size:
            return {" ".join(tokens)} if tokens else set()
        return {
            " ".join(tokens[i : i + self._shingle_size])
            for i in range(len(tokens) - self._shingle_size + 1)
        }

    def _hash_shingle(self, shingle: str) -> int:
        return int(hashlib.md5(shingle.encode()).hexdigest(), 16)

    def _minhash_signature(self, shingles: set[str]) -> list[int]:
        if not shingles:
            return [0] * self._num_hashes

        hashes = [self._hash_shingle(s) for s in shingles]
        signature = []
        for i in range(self._num_hashes):
            min_hash = min((h + i * 0x5BD1E995) % (2**32) for h in hashes)
            signature.append(min_hash)
        return signature

    def _jaccard_similarity(self, sig1: list[int], sig2: list[int]) -> float:
        if not sig1 or not sig2:
            return 0.0
        matches = sum(1 for a, b in zip(sig1, sig2) if a == b)
        return matches / len(sig1)

    def deduplicate(self, items: list[Any], text_attr: str = "text") -> DedupResult:
        if not items:
            return DedupResult(unique=[], duplicates=[])

        signatures: list[tuple[Any, list[int], str]] = []
        for item in items:
            text = getattr(item, text_attr, None)
            if text is None and isinstance(item, dict):
                text = item.get(text_attr, "")
            text = text or ""
            tokens = self._tokenize(text)
            shingles = self._get_shingles(tokens)
            sig = self._minhash_signature(shingles)
            item_id = str(getattr(item, "id", id(item)))
            signatures.append((item, sig, item_id))

        unique: list[Any] = []
        duplicates: list[tuple[Any, str]] = []
        seen_sigs: list[tuple[list[int], str]] = []

        for item, sig, item_id in signatures:
            is_dup = False
            dup_of = ""
            for seen_sig, seen_id in seen_sigs:
                similarity = self._jaccard_similarity(sig, seen_sig)
                if similarity >= self._threshold:
                    is_dup = True
                    dup_of = seen_id
                    break

            if is_dup:
                duplicates.append((item, dup_of))
            else:
                unique.append(item)
                seen_sigs.append((sig, item_id))

        return DedupResult(unique=unique, duplicates=duplicates)

    def deduplicate_texts(self, texts: list[str]) -> DedupResult:
        """Convenience method for plain text lists."""

        @dataclass
        class TextItem:
            text: str
            id: int

        items = [TextItem(text=t, id=i) for i, t in enumerate(texts)]
        result = self.deduplicate(items, text_attr="text")
        return DedupResult(
            unique=[it.text for it in result.unique],
            duplicates=[(it.text, dup_id) for it, dup_id in result.duplicates],
        )
