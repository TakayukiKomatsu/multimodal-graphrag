"""Chunker adapter."""

from __future__ import annotations

import logging
from uuid import UUID

from graphrag_core.domain.entities import Document, Chunk, SourcePointer
from graphrag_core.domain.ports.outbound import ChunkerPort

logger = logging.getLogger(__name__)


class SlidingWindowChunker(ChunkerPort):
    """Adapter for text chunking using sliding window."""

    def __init__(
        self,
        split_on_paragraph: bool = True,
        split_on_sentence: bool = True,
        min_chunk_size: int = 100,
    ) -> None:
        """Initialize chunker.

        Args:
            split_on_paragraph: Try to split on paragraph boundaries.
            split_on_sentence: Try to split on sentence boundaries.
            min_chunk_size: Minimum chunk size in characters.
        """
        self._split_on_paragraph = split_on_paragraph
        self._split_on_sentence = split_on_sentence
        self._min_chunk_size = min_chunk_size

    async def chunk(
        self,
        document: Document,
        chunk_size: int = 1000,
        overlap: float = 0.1,
    ) -> list[Chunk]:
        """Chunk a document into smaller pieces."""
        text = document.cleaned_text or document.raw_text
        if not text:
            return []

        overlap_size = int(chunk_size * overlap)
        chunks: list[Chunk] = []
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Try to find a good break point
            if end < len(text):
                end = self._find_break_point(text, start, end, chunk_size)

            chunk_text = text[start:end].strip()

            if chunk_text and len(chunk_text) >= self._min_chunk_size:
                chunks.append(Chunk(
                    document_id=document.id,
                    raw_text=chunk_text,
                    source_pointer=SourcePointer(
                        start_char=start,
                        end_char=end,
                    ),
                    sequence_index=len(chunks),
                ))
                # At end of text, no overlap needed - exit loop
                if end >= len(text):
                    break
                # Move start with overlap for normal chunks
                new_start = end - overlap_size
                # Ensure we always make forward progress
                start = max(new_start, start + 1)
            else:
                # Skip small chunks but ensure progress
                start = end

        logger.debug(f"Created {len(chunks)} chunks from document {document.id}")
        return chunks

    def _find_break_point(
        self,
        text: str,
        start: int,
        end: int,
        chunk_size: int,
    ) -> int:
        """Find a good break point near the target end position."""
        search_start = max(start, end - int(chunk_size * 0.2))

        # Try paragraph break first
        if self._split_on_paragraph:
            para_break = text.rfind("\n\n", search_start, end)
            if para_break > search_start:
                return para_break + 2

        # Try sentence break
        if self._split_on_sentence:
            for punct in [". ", "! ", "? ", ".\n", "!\n", "?\n"]:
                sent_break = text.rfind(punct, search_start, end)
                if sent_break > search_start:
                    return sent_break + len(punct)

        # Try any newline
        newline = text.rfind("\n", search_start, end)
        if newline > search_start:
            return newline + 1

        # Try space
        space = text.rfind(" ", search_start, end)
        if space > search_start:
            return space + 1

        return end
