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
    QAService,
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
    CrossEncoderReranker,
    NoOpReranker,
)
from graphrag_core.infrastructure.adapters.ingestors import ExtractorType
from graphrag_core.infrastructure.config.pipeline_settings import (
    PipelineSettings,
    get_mode_settings,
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
        mode_settings: PipelineSettings | None = None,
        extractor: ExtractorType = ExtractorType.AUTO,
    ) -> None:
        """Initialize container with configuration.

        Args:
            cache_path: Path to SQLite cache database (only used if use_cache=True).
            embedder_model: Sentence transformer model name.
            use_cache: Whether to use SQLite cache (default: False, uses NullCache).
            extractor: Web content extraction strategy.
        """
        self._cache_path = cache_path or ".graphrag_cache.db"
        self._embedder_model = embedder_model
        self._use_cache = use_cache
        self._settings = mode_settings or get_mode_settings()
        self._extractor = extractor

        # Lazy-initialized services
        self._cache: SqliteCache | NullCache | None = None
        self._ingest_service: IngestService | None = None
        self._process_service: ProcessService | None = None
        self._enrich_service: EnrichService | None = None
        self._export_service: ExportService | None = None
        self._evaluate_service: EvaluateService | None = None
        self._qa_service: QAService | None = None
        self._reranker: CrossEncoderReranker | NoOpReranker | None = None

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
                "web": WebIngestor(cache=self.cache, extractor=self._extractor),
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
                text_cleaner=TextCleaner(
                    remove_boilerplate=self._settings.cleaner.remove_boilerplate,
                    boilerplate_patterns=self._settings.cleaner.boilerplate_patterns,
                    drop_short_blocks=self._settings.cleaner.drop_short_blocks,
                ),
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
                entity_extractor=SpacyEntityExtractor(
                    entity_types=self._settings.entities.allowed_types,
                    stopwords=self._settings.entities.stopwords,
                    max_tokens=self._settings.entities.max_tokens,
                    max_length=self._settings.entities.max_length,
                    min_length=self._settings.entities.min_length,
                    allow_digits=self._settings.entities.allow_digits,
                    allow_lower_single=self._settings.entities.allow_lower_single,
                ),
                edge_builder=SemanticEdgeBuilder(
                    similarity_threshold=self._settings.edges.similarity_threshold,
                ),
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

    @property
    def reranker(self) -> CrossEncoderReranker | NoOpReranker:
        """Get reranker instance."""
        if self._reranker is None:
            try:
                self._reranker = CrossEncoderReranker()
            except Exception:
                self._reranker = NoOpReranker()
        return self._reranker

    @property
    def qa_service(self) -> QAService:
        """Get QA service instance."""
        if self._qa_service is None:
            self._qa_service = QAService(
                embedder=self.process_service._embedder,
                reranker=self.reranker,
            )
        return self._qa_service


# Global container instance
_container: Container | None = None


def get_container() -> Container:
    """Get or create the global container instance."""
    global _container
    if _container is None:
        _container = Container()
    return _container


def build_container_with_mode(
    mode: str | None = None,
    remove_boilerplate: bool | None = None,
    drop_short_blocks: bool | None = None,
    entity_types: list[str] | None = None,
    allow_digits: bool | None = None,
    allow_lower_single: bool | None = None,
    edge_similarity_threshold: float | None = None,
    extractor: ExtractorType | str | None = None,
    *,
    cache_path: str | None = None,
    embedder_model: str = "all-MiniLM-L6-v2",
    use_cache: bool = False,
) -> Container:
    settings = get_mode_settings(
        mode=mode,
        remove_boilerplate=remove_boilerplate,
        drop_short_blocks=drop_short_blocks,
        entity_types=entity_types,
        allow_digits=allow_digits,
        allow_lower_single=allow_lower_single,
        edge_similarity_threshold=edge_similarity_threshold,
    )
    resolved_extractor = ExtractorType.AUTO
    if extractor is not None:
        if isinstance(extractor, ExtractorType):
            resolved_extractor = extractor
        else:
            resolved_extractor = ExtractorType(extractor)
    return Container(
        cache_path=cache_path,
        embedder_model=embedder_model,
        use_cache=use_cache,
        mode_settings=settings,
        extractor=resolved_extractor,
    )


def reset_container() -> None:
    """Reset the global container (for testing)."""
    global _container
    _container = None
