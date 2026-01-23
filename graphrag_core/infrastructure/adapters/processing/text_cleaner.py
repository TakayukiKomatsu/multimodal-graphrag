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
        remove_boilerplate: bool = True,
        boilerplate_patterns: list[str] | None = None,
        drop_short_blocks: bool = True,
    ) -> None:
        """Initialize text cleaner.

        Args:
            normalize_unicode: Normalize unicode characters.
            remove_control_chars: Remove control characters.
            normalize_whitespace: Normalize whitespace.
            remove_urls: Remove URLs from text.
            remove_emails: Remove email addresses.
            lowercase: Convert to lowercase.
            remove_boilerplate: Drop common boilerplate/navigation lines.
            boilerplate_patterns: Regex patterns (case-insensitive) for boilerplate lines.
            drop_short_blocks: Drop runs of short, nav-like lines.
        """
        self._normalize_unicode = normalize_unicode
        self._remove_control_chars = remove_control_chars
        self._normalize_whitespace = normalize_whitespace
        self._remove_urls = remove_urls
        self._remove_emails = remove_emails
        self._lowercase = lowercase
        self._remove_boilerplate = remove_boilerplate
        self._boilerplate_patterns = (
            [
                r"^\s*skip to content",
                r"^\s*open menu",
                r"^\s*close menu",
                r"completion percentage",
                r"help us translate",
                r"^\s*next: t-shirt",
                r"^\s*t-shirt",
                r"^\s*questions\? found a bug\?",
            ]
            if boilerplate_patterns is None
            else boilerplate_patterns
        )
        self._drop_short_blocks = drop_short_blocks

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
                char
                for char in result
                if not unicodedata.category(char).startswith("C") or char in "\n\t\r"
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

        # Remove boilerplate/navigation noise
        if self._remove_boilerplate and result:
            lines = result.split("\n")
            cleaned_lines: list[str] = []
            for line in lines:
                if not line:
                    continue
                lower_line = line.lower()
                if any(
                    re.search(pattern, lower_line, re.IGNORECASE)
                    for pattern in self._boilerplate_patterns
                ):
                    continue
                cleaned_lines.append(line)

            if self._drop_short_blocks:

                def strip_short_blocks(values: list[str]) -> list[str]:
                    output: list[str] = []
                    block: list[str] = []

                    def flush_block() -> None:
                        nonlocal block
                        if len(block) < 5:
                            output.extend(block)
                        block = []

                    for entry in values:
                        is_short = len(entry) <= 40 and not re.search(r"[.!?]", entry)
                        if is_short:
                            block.append(entry)
                        else:
                            flush_block()
                            output.append(entry)
                    flush_block()
                    return output

                cleaned_lines = strip_short_blocks(cleaned_lines)
            result = "\n".join(cleaned_lines)

        # Lowercase
        if self._lowercase:
            result = result.lower()

        return result

    async def clean_document(self, document: Document) -> Document:
        """Clean a document's raw text and update cleaned_text field."""
        cleaned = await self.clean(document.raw_text)
        document.cleaned_text = cleaned
        return document
