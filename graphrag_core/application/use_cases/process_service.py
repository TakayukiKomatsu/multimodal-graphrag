"""Process use case implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from graphrag_core.domain.ports.inbound import (
    ProcessUseCase,
    ProcessCommand,
    ProcessResult,
)

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Topic
    from graphrag_core.domain.ports.outbound import (
        TextCleanerPort,
        ChunkerPort,
        EmbedderPort,
        TopicIdentifierPort,
        CachePort,
    )

logger = logging.getLogger(__name__)


class ProcessService(ProcessUseCase):
    """Service implementation for document processing."""

    def __init__(
        self,
        text_cleaner: TextCleanerPort,
        chunker: ChunkerPort,
        embedder: EmbedderPort,
        topic_identifier: TopicIdentifierPort,
        cache: CachePort | None = None,
    ) -> None:
        """Initialize process service.

        Args:
            text_cleaner: Port for text cleaning.
            chunker: Port for text chunking.
            embedder: Port for embedding generation.
            topic_identifier: Port for topic identification.
            cache: Optional cache for embeddings.
        """
        self._text_cleaner = text_cleaner
        self._chunker = chunker
        self._embedder = embedder
        self._topic_identifier = topic_identifier
        self._cache = cache

    async def process(self, command: ProcessCommand) -> ProcessResult:
        """Process documents: clean, chunk, embed, identify topics."""
        errors: list[str] = []
        processed_docs: list[Document] = []
        all_chunks: list[Chunk] = []
        topics: list[Topic] = []

        # Step 1: Clean documents
        logger.info(f"Cleaning {len(command.documents)} documents")
        for doc in command.documents:
            try:
                cleaned_doc = await self._text_cleaner.clean_document(doc)
                processed_docs.append(cleaned_doc)
            except Exception as e:
                logger.exception(f"Error cleaning document {doc.id}")
                errors.append(f"Error cleaning document {doc.id}: {e}")
                processed_docs.append(doc)  # Keep original if cleaning fails

        # Step 2: Chunk documents
        logger.info("Chunking documents")
        for doc in processed_docs:
            try:
                chunks = await self._chunker.chunk(
                    document=doc,
                    chunk_size=command.chunk_size,
                    overlap=command.chunk_overlap,
                )
                all_chunks.extend(chunks)
            except Exception as e:
                logger.exception(f"Error chunking document {doc.id}")
                errors.append(f"Error chunking document {doc.id}: {e}")

        if not all_chunks:
            logger.warning("No chunks generated")
            return ProcessResult(
                documents=processed_docs,
                chunks=[],
                topics=[],
                errors=errors,
            )

        # Step 3: Generate embeddings
        logger.info(f"Generating embeddings for {len(all_chunks)} chunks")
        try:
            all_chunks = await self._embedder.embed_chunks(all_chunks)
        except Exception as e:
            logger.exception("Error generating embeddings")
            errors.append(f"Error generating embeddings: {e}")

        # Step 4: Identify topics
        logger.info("Identifying topics")
        try:
            topics, all_chunks = await self._topic_identifier.identify(
                chunks=all_chunks,
                num_topics=command.num_topics,
            )
        except Exception as e:
            logger.exception("Error identifying topics")
            errors.append(f"Error identifying topics: {e}")

        logger.info(f"Processing complete: {len(all_chunks)} chunks, {len(topics)} topics")

        return ProcessResult(
            documents=processed_docs,
            chunks=all_chunks,
            topics=topics,
            errors=errors,
        )
