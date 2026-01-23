"""Quality scorer for documents and chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class QualityScore:
    """Quality assessment result."""

    score: float
    passed: bool
    reasons: list[str]


class ContentQualityScorer:
    """Scores content quality to filter low-quality pages."""

    def __init__(
        self,
        min_length: int = 200,
        max_boilerplate_ratio: float = 0.5,
        min_word_count: int = 50,
        min_sentence_count: int = 3,
        quality_threshold: float = 0.5,
    ) -> None:
        self._min_length = min_length
        self._max_boilerplate_ratio = max_boilerplate_ratio
        self._min_word_count = min_word_count
        self._min_sentence_count = min_sentence_count
        self._threshold = quality_threshold

    def score(self, text: str) -> QualityScore:
        if not text:
            return QualityScore(score=0.0, passed=False, reasons=["empty content"])

        reasons: list[str] = []
        scores: list[float] = []

        length_score = min(len(text) / max(self._min_length * 5, 1), 1.0)
        scores.append(length_score)
        if len(text) < self._min_length:
            reasons.append(f"too short ({len(text)} < {self._min_length})")

        words = text.split()
        word_score = min(len(words) / max(self._min_word_count * 3, 1), 1.0)
        scores.append(word_score)
        if len(words) < self._min_word_count:
            reasons.append(f"too few words ({len(words)} < {self._min_word_count})")

        sentences = re.split(r"[.!?]+", text)
        sentences = [s for s in sentences if len(s.strip()) > 10]
        sentence_score = min(len(sentences) / max(self._min_sentence_count * 2, 1), 1.0)
        scores.append(sentence_score)
        if len(sentences) < self._min_sentence_count:
            reasons.append(f"too few sentences ({len(sentences)} < {self._min_sentence_count})")

        boilerplate_patterns = [
            r"cookie",
            r"privacy policy",
            r"terms of service",
            r"subscribe",
            r"newsletter",
            r"sign up",
            r"log in",
            r"share on",
            r"follow us",
            r"all rights reserved",
        ]
        lower_text = text.lower()
        boilerplate_hits = sum(1 for p in boilerplate_patterns if p in lower_text)
        boilerplate_ratio = boilerplate_hits / len(boilerplate_patterns)
        boilerplate_score = 1.0 - boilerplate_ratio
        scores.append(boilerplate_score)
        if boilerplate_ratio > self._max_boilerplate_ratio:
            reasons.append(f"high boilerplate ratio ({boilerplate_ratio:.1%})")

        unique_words = set(w.lower() for w in words if len(w) > 2)
        diversity = len(unique_words) / max(len(words), 1)
        diversity_score = min(diversity / 0.3, 1.0)
        scores.append(diversity_score)
        if diversity < 0.15:
            reasons.append(f"low vocabulary diversity ({diversity:.1%})")

        final_score = sum(scores) / len(scores) if scores else 0.0
        passed = final_score >= self._threshold and len(reasons) <= 1

        return QualityScore(score=final_score, passed=passed, reasons=reasons)

    def filter_documents(self, documents: list, text_attr: str = "raw_text") -> tuple[list, list]:
        """Split documents into passed and rejected lists."""
        passed = []
        rejected = []
        for doc in documents:
            text = getattr(doc, text_attr, "") or ""
            result = self.score(text)
            if result.passed:
                passed.append(doc)
            else:
                rejected.append((doc, result.reasons))
        return passed, rejected
