"""Text cleaner adapter."""

from __future__ import annotations

import re
import unicodedata

from graphrag_core.domain.entities import Document
from graphrag_core.domain.ports.outbound import TextCleanerPort


class TextCleaner(TextCleanerPort):
    """Adapter for text cleaning operations."""

    def __init__(
        self,
        normalize_unicode: bool = True,
        remove_control_chars: bool = True,
        normalize_whitespace: bool = True,
        remove_urls: bool = False,
        remove_emails: bool = False,
        lowercase: bool = False,
    ) -> None:
        """Initialize text cleaner.

        Args:
            normalize_unicode: Normalize unicode characters.
            remove_control_chars: Remove control characters.
            normalize_whitespace: Normalize whitespace.
            remove_urls: Remove URLs from text.
            remove_emails: Remove email addresses.
            lowercase: Convert to lowercase.
        """
        self._normalize_unicode = normalize_unicode
        self._remove_control_chars = remove_control_chars
        self._normalize_whitespace = normalize_whitespace
        self._remove_urls = remove_urls
        self._remove_emails = remove_emails
        self._lowercase = lowercase

    async def clean(self, text: str) -> str:
        """Clean raw text."""
        if not text:
            return ""

        result = text

        # Normalize unicode
        if self._normalize_unicode:
            result = unicodedata.normalize("NFKC", result)

        # Remove control characters (except newlines and tabs)
        if self._remove_control_chars:
            result = "".join(
                char for char in result
                if not unicodedata.category(char).startswith("C")
                or char in "\n\t\r"
            )

        # Remove URLs
        if self._remove_urls:
            result = re.sub(r"https?://\S+", "", result)
            result = re.sub(r"www\.\S+", "", result)

        # Remove emails
        if self._remove_emails:
            result = re.sub(r"\S+@\S+\.\S+", "", result)

        # Normalize whitespace
        if self._normalize_whitespace:
            # Replace multiple spaces with single space
            result = re.sub(r"[ \t]+", " ", result)
            # Replace multiple newlines with double newline
            result = re.sub(r"\n\s*\n", "\n\n", result)
            # Strip lines
            lines = [line.strip() for line in result.split("\n")]
            result = "\n".join(lines)
            # Remove leading/trailing whitespace
            result = result.strip()

        # Lowercase
        if self._lowercase:
            result = result.lower()

        return result

    async def clean_document(self, document: Document) -> Document:
        """Clean a document's raw text and update cleaned_text field."""
        cleaned = await self.clean(document.raw_text)
        document.cleaned_text = cleaned
        return document
