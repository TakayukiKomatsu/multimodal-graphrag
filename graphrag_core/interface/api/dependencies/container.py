"""Dependency injection container."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from graphrag_core.application import (
    IngestService,
    ProcessService,
    EnrichService,
    ExportService,
    EvaluateService,
)
from graphrag_core.infrastructure import (
    TextIngestor,
    PdfIngestor,
    ImageIngestor,
    AudioIngestor,
    WebIngestor,
    WebCrawler,
    TextCleaner,
    SlidingWindowChunker,
    SentenceTransformerEmbedder,
    ClusterTopicIdentifier,
    SpacyEntityExtractor,
    JsonlGraphExporter,
    SemanticEdgeBuilder,
    SqliteCache,
    NullCache,
    InMemoryDocumentRepository,
    InMemoryChunkRepository,
    InMemoryEntityRepository,
    InMemoryTopicRepository,
    InMemoryEdgeRepository,
)
from graphrag_core.domain.entities import Document, Chunk, Topic, Entity, GraphEdge

if TYPE_CHECKING:
    from graphrag_core.domain.ports.inbound import (
        IngestUseCase,
        ProcessUseCase,
        EnrichUseCase,
        ExportUseCase,
        EvaluateUseCase,
    )


@dataclass
class PipelineState:
    """State of the current pipeline."""

    documents: list[Document]
    chunks: list[Chunk]
    topics: list[Topic]
    entities: list[Entity]
    edges: list[GraphEdge]

    def __init__(self) -> None:
        self.documents = []
        self.chunks = []
        self.topics = []
        self.entities = []
        self.edges = []

    def clear(self) -> None:
        """Clear all state."""
        self.documents = []
        self.chunks = []
        self.topics = []
        self.entities = []
        self.edges = []


class Container:
    """Dependency injection container for the application."""

    def __init__(
        self,
        cache_path: str | None = None,
        embedder_model: str = "all-MiniLM-L6-v2",
        use_cache: bool = False,
    ) -> None:
        """Initialize container with configuration.

        Args:
            cache_path: Path to SQLite cache database (only used if use_cache=True).
            embedder_model: Sentence transformer model name.
            use_cache: Whether to use SQLite cache (default: False, uses NullCache).
        """
        self._cache_path = cache_path or ".graphrag_cache.db"
        self._embedder_model = embedder_model
        self._use_cache = use_cache

        # Lazy-initialized services
        self._cache: SqliteCache | NullCache | None = None
        self._ingest_service: IngestService | None = None
        self._process_service: ProcessService | None = None
        self._enrich_service: EnrichService | None = None
        self._export_service: ExportService | None = None
        self._evaluate_service: EvaluateService | None = None

        # State
        self._state = PipelineState()

    @property
    def state(self) -> PipelineState:
        """Get pipeline state."""
        return self._state

    @property
    def cache(self) -> SqliteCache | NullCache:
        """Get cache instance."""
        if self._cache is None:
            if self._use_cache:
                self._cache = SqliteCache(db_path=self._cache_path)
            else:
                self._cache = NullCache()
        return self._cache

    @property
    def ingest_service(self) -> IngestService:
        """Get ingest service instance."""
        if self._ingest_service is None:
            ingestors = {
                "text": TextIngestor(),
                "pdf": PdfIngestor(cache=self.cache),
                "image": ImageIngestor(cache=self.cache),
                "audio": AudioIngestor(cache=self.cache),
                "web": WebIngestor(cache=self.cache),
            }
            web_ingestor = ingestors["web"]
            crawler = WebCrawler(web_ingestor=web_ingestor, cache=self.cache)

            self._ingest_service = IngestService(
                ingestors=ingestors,
                crawler=crawler,
                cache=self.cache,
            )
        return self._ingest_service

    @property
    def process_service(self) -> ProcessService:
        """Get process service instance."""
        if self._process_service is None:
            self._process_service = ProcessService(
                text_cleaner=TextCleaner(),
                chunker=SlidingWindowChunker(),
                embedder=SentenceTransformerEmbedder(
                    model_name=self._embedder_model,
                    cache=self.cache,
                ),
                topic_identifier=ClusterTopicIdentifier(),
                cache=self.cache,
            )
        return self._process_service

    @property
    def enrich_service(self) -> EnrichService:
        """Get enrich service instance."""
        if self._enrich_service is None:
            self._enrich_service = EnrichService(
                entity_extractor=SpacyEntityExtractor(),
                edge_builder=SemanticEdgeBuilder(),
            )
        return self._enrich_service

    @property
    def export_service(self) -> ExportService:
        """Get export service instance."""
        if self._export_service is None:
            self._export_service = ExportService(
                exporter=JsonlGraphExporter(),
            )
        return self._export_service

    @property
    def evaluate_service(self) -> EvaluateService:
        """Get evaluate service instance."""
        if self._evaluate_service is None:
            self._evaluate_service = EvaluateService()
        return self._evaluate_service


# Global container instance
_container: Container | None = None


def get_container() -> Container:
    """Get or create the global container instance."""
    global _container
    if _container is None:
        _container = Container()
    return _container


def reset_container() -> None:
    """Reset the global container (for testing)."""
    global _container
    _container = None
