"""Command-line interface for GraphRAG Core."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import Optional, List

import click

from graphrag_core.domain.ports.inbound import (
    IngestFilesCommand,
    IngestUrlsCommand,
    ProcessCommand,
    EnrichCommand,
    ExportCommand,
    EvaluateCommand,
)
from graphrag_core.interface.api.dependencies import get_container

logger = logging.getLogger(__name__)


def setup_logging(verbose: bool) -> None:
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging")
def cli(verbose: bool) -> None:
    """GraphRAG Core - Multimodal data ingestion pipeline."""
    setup_logging(verbose)


@cli.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True))
@click.option("--no-ocr", is_flag=True, help="Skip OCR for images")
@click.option("--no-asr", is_flag=True, help="Skip ASR for audio")
def ingest_files(paths: tuple[str, ...], no_ocr: bool, no_asr: bool) -> None:
    """Ingest documents from file paths."""

    async def _run():
        container = get_container()
        command = IngestFilesCommand(
            paths=[Path(p) for p in paths],
            no_ocr=no_ocr,
            no_asr=no_asr,
        )
        result = await container.ingest_service.ingest_files(command)
        container.state.documents.extend(result.documents)

        click.echo(f"Ingested {len(result.documents)} documents")
        if result.errors:
            for error in result.errors:
                click.echo(f"  Error: {error}", err=True)

    asyncio.run(_run())


@cli.command()
@click.option("--urls", "-u", multiple=True, help="URLs to ingest")
@click.option("--urls-file", type=click.Path(exists=True), help="File containing URLs")
@click.option("--seed-url", help="Seed URL for crawling")
@click.option("--crawl", is_flag=True, help="Enable web crawling")
@click.option("--max-depth", default=2, help="Maximum crawl depth")
@click.option("--max-pages", default=50, help="Maximum pages to crawl")
@click.option(
    "--same-domain-only/--no-same-domain-only", default=True, help="Only crawl same domain"
)
@click.option("--respect-robots/--ignore-robots", default=True, help="Respect robots.txt")
@click.option("--include-pattern", help="URL include regex pattern")
@click.option("--exclude-pattern", help="URL exclude regex pattern")
def ingest_urls(
    urls: tuple[str, ...],
    urls_file: Optional[str],
    seed_url: Optional[str],
    crawl: bool,
    max_depth: int,
    max_pages: int,
    same_domain_only: bool,
    respect_robots: bool,
    include_pattern: Optional[str],
    exclude_pattern: Optional[str],
) -> None:
    """Ingest documents from URLs."""

    async def _run():
        container = get_container()
        command = IngestUrlsCommand(
            urls=list(urls) if urls else None,
            urls_file=Path(urls_file) if urls_file else None,
            seed_url=seed_url,
            crawl=crawl,
            max_depth=max_depth,
            max_pages=max_pages,
            same_domain_only=same_domain_only,
            respect_robots=respect_robots,
            include_pattern=include_pattern,
            exclude_pattern=exclude_pattern,
        )
        result = await container.ingest_service.ingest_urls(command)
        container.state.documents.extend(result.documents)

        click.echo(f"Ingested {len(result.documents)} documents from URLs")
        if result.errors:
            for error in result.errors:
                click.echo(f"  Error: {error}", err=True)

    asyncio.run(_run())


@cli.command()
@click.option("--chunk-size", default=1000, help="Target chunk size")
@click.option("--chunk-overlap", default=0.1, help="Chunk overlap fraction")
@click.option("--embedder-model", default="all-MiniLM-L6-v2", help="Embedder model")
@click.option("--topic-method", default="cluster", help="Topic identification method")
@click.option("--num-topics", type=int, help="Number of topics")
@click.option("--mode", type=click.Choice(["strict", "balanced", "permissive"]), help="Mode preset")
@click.option(
    "--remove-boilerplate/--keep-boilerplate", default=None, help="Override boilerplate removal"
)
@click.option(
    "--drop-short-blocks/--keep-short-blocks", default=None, help="Drop short nav-like blocks"
)
@click.option("--entity-type", multiple=True, help="Allowed entity labels")
@click.option("--allow-digits/--no-allow-digits", default=None, help="Allow digits in entities")
@click.option(
    "--allow-lower-single/--no-allow-lower-single",
    default=None,
    help="Allow lowercase single-token entities",
)
@click.option("--edge-sim-threshold", type=float, help="Edge similarity threshold")
def process(
    chunk_size: int,
    chunk_overlap: float,
    embedder_model: str,
    topic_method: str,
    num_topics: Optional[int],
    mode: Optional[str],
    remove_boilerplate: Optional[bool],
    drop_short_blocks: Optional[bool],
    entity_type: tuple[str, ...],
    allow_digits: Optional[bool],
    allow_lower_single: Optional[bool],
    edge_sim_threshold: Optional[float],
) -> None:
    """Process ingested documents."""

    async def _run():
        from graphrag_core.interface.api.dependencies.container import build_container_with_mode

        container = build_container_with_mode(
            mode=mode,
            remove_boilerplate=remove_boilerplate,
            drop_short_blocks=drop_short_blocks,
            entity_types=list(entity_type) if entity_type else None,
            allow_digits=allow_digits,
            allow_lower_single=allow_lower_single,
            edge_similarity_threshold=edge_sim_threshold,
            embedder_model=embedder_model,
        )

        if not container.state.documents:
            click.echo("No documents to process. Ingest documents first.", err=True)
            sys.exit(1)

        command = ProcessCommand(
            documents=container.state.documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedder_model=embedder_model,
            topic_method=topic_method,
            num_topics=num_topics,
        )
        result = await container.process_service.process(command)
        container.state.documents = result.documents
        container.state.chunks = result.chunks
        container.state.topics = result.topics

        click.echo(f"Processed {len(result.documents)} documents")
        click.echo(f"  Chunks: {len(result.chunks)}")
        click.echo(f"  Topics: {len(result.topics)}")
        if result.errors:
            for error in result.errors:
                click.echo(f"  Error: {error}", err=True)

    asyncio.run(_run())


@cli.command()
@click.option("--entity-extractor", default="local", help="Entity extractor type")
@click.option("--build-edges/--no-build-edges", default=True, help="Build semantic edges")
@click.option("--topk-similarity", default=3, help="Top-k similar entities for edges")
@click.option("--mode", type=click.Choice(["strict", "balanced", "permissive"]), help="Mode preset")
@click.option(
    "--remove-boilerplate/--keep-boilerplate", default=None, help="Override boilerplate removal"
)
@click.option(
    "--drop-short-blocks/--keep-short-blocks", default=None, help="Drop short nav-like blocks"
)
@click.option("--entity-type", multiple=True, help="Allowed entity labels")
@click.option("--allow-digits/--no-allow-digits", default=None, help="Allow digits in entities")
@click.option(
    "--allow-lower-single/--no-allow-lower-single",
    default=None,
    help="Allow lowercase single-token entities",
)
@click.option("--edge-sim-threshold", type=float, help="Edge similarity threshold")
def enrich(
    entity_extractor: str,
    build_edges: bool,
    topk_similarity: int,
    mode: Optional[str],
    remove_boilerplate: Optional[bool],
    drop_short_blocks: Optional[bool],
    entity_type: tuple[str, ...],
    allow_digits: Optional[bool],
    allow_lower_single: Optional[bool],
    edge_sim_threshold: Optional[float],
) -> None:
    """Enrich data with entities and edges."""

    async def _run():
        from graphrag_core.interface.api.dependencies.container import build_container_with_mode

        container = build_container_with_mode(
            mode=mode,
            remove_boilerplate=remove_boilerplate,
            drop_short_blocks=drop_short_blocks,
            entity_types=list(entity_type) if entity_type else None,
            allow_digits=allow_digits,
            allow_lower_single=allow_lower_single,
            edge_similarity_threshold=edge_sim_threshold,
        )

        if not container.state.chunks:
            click.echo("No chunks to enrich. Process documents first.", err=True)
            sys.exit(1)

        command = EnrichCommand(
            documents=container.state.documents,
            chunks=container.state.chunks,
            topics=container.state.topics,
            entity_extractor=entity_extractor,
            build_edges=build_edges,
            topk_similarity=topk_similarity,
        )
        result = await container.enrich_service.enrich(command)
        container.state.entities = result.entities
        container.state.edges = result.edges

        click.echo(f"Extracted {len(result.entities)} entities")
        click.echo(f"  Edges: {len(result.edges)}")
        if result.errors:
            for error in result.errors:
                click.echo(f"  Error: {error}", err=True)

    asyncio.run(_run())


@cli.command()
@click.argument("output_dir", type=click.Path())
@click.option("--format", "export_format", default="jsonl", help="Export format (jsonl or parquet)")
def export(output_dir: str, export_format: str) -> None:
    """Export graph data to files."""

    async def _run():
        container = get_container()

        if not container.state.documents and not container.state.chunks:
            click.echo("No data to export. Run the pipeline first.", err=True)
            sys.exit(1)

        command = ExportCommand(
            output_dir=Path(output_dir),
            documents=container.state.documents,
            chunks=container.state.chunks,
            topics=container.state.topics,
            entities=container.state.entities,
            edges=container.state.edges,
            format=export_format,
        )
        result = await container.export_service.export(command)

        click.echo(f"Exported to {result.output_dir}")
        for name, path in result.files.items():
            click.echo(f"  {name}: {path}")
        if result.errors:
            for error in result.errors:
                click.echo(f"  Error: {error}", err=True)

    asyncio.run(_run())


@cli.command()
@click.option("--output-dir", type=click.Path(), help="Output directory for report")
def evaluate(output_dir: Optional[str]) -> None:
    """Evaluate pipeline output quality."""

    async def _run():
        container = get_container()

        if not container.state.chunks:
            click.echo("No data to evaluate. Run the pipeline first.", err=True)
            sys.exit(1)

        command = EvaluateCommand(
            documents=container.state.documents,
            chunks=container.state.chunks,
            topics=container.state.topics,
            entities=container.state.entities,
            edges=container.state.edges,
            output_dir=Path(output_dir) if output_dir else None,
        )
        result = await container.evaluate_service.evaluate(command)

        click.echo(f"Overall Score: {result.overall_score:.1f}")
        click.echo(f"\nSummary:")
        for key, value in result.summary.items():
            click.echo(f"  {key}: {value}")

        if result.warnings:
            click.echo(f"\nWarnings:")
            for warning in result.warnings:
                click.echo(f"  - {warning}")

        if result.report_path:
            click.echo(f"\nReport saved to: {result.report_path}")

    asyncio.run(_run())


@cli.command()
@click.argument("paths", nargs=-1, type=click.Path(exists=True))
@click.option("--urls", "-u", multiple=True, help="URLs to ingest")
@click.option("--seed-url", help="Seed URL for crawling")
@click.option("--crawl", is_flag=True, help="Enable web crawling")
@click.option("--no-ocr", is_flag=True, help="Skip OCR")
@click.option("--no-asr", is_flag=True, help="Skip ASR")
@click.option("--chunk-size", default=1000, help="Target chunk size")
@click.option("--chunk-overlap", default=0.1, help="Chunk overlap fraction")
@click.option("--embedder-model", default="all-MiniLM-L6-v2", help="Embedder model")
@click.option("--num-topics", type=int, help="Number of topics")
@click.option("--extract-entities/--no-extract-entities", default=True, help="Extract entities")
@click.option("--build-edges/--no-build-edges", default=True, help="Build semantic edges")
@click.option("--output-dir", "-o", required=True, type=click.Path(), help="Output directory")
@click.option("--format", "export_format", default="jsonl", help="Export format")
@click.option("--mode", type=click.Choice(["strict", "balanced", "permissive"]), help="Mode preset")
@click.option(
    "--remove-boilerplate/--keep-boilerplate", default=None, help="Override boilerplate removal"
)
@click.option(
    "--drop-short-blocks/--keep-short-blocks", default=None, help="Drop short nav-like blocks"
)
@click.option("--entity-type", multiple=True, help="Allowed entity labels")
@click.option("--allow-digits/--no-allow-digits", default=None, help="Allow digits in entities")
@click.option(
    "--allow-lower-single/--no-allow-lower-single",
    default=None,
    help="Allow lowercase single-token entities",
)
@click.option("--edge-sim-threshold", type=float, help="Edge similarity threshold")
@click.option(
    "--extractor",
    type=click.Choice(["auto", "trafilatura", "readability", "beautifulsoup"]),
    default="auto",
    help="Web content extractor strategy",
)
def run(
    paths: tuple[str, ...],
    urls: tuple[str, ...],
    seed_url: Optional[str],
    crawl: bool,
    no_ocr: bool,
    no_asr: bool,
    chunk_size: int,
    chunk_overlap: float,
    embedder_model: str,
    num_topics: Optional[int],
    extract_entities: bool,
    build_edges: bool,
    output_dir: str,
    export_format: str,
    mode: Optional[str],
    remove_boilerplate: Optional[bool],
    drop_short_blocks: Optional[bool],
    entity_type: tuple[str, ...],
    allow_digits: Optional[bool],
    allow_lower_single: Optional[bool],
    edge_sim_threshold: Optional[float],
    extractor: str,
) -> None:
    """Run the full GraphRAG pipeline."""

    async def _run():
        from graphrag_core.interface.api.dependencies.container import build_container_with_mode

        container = build_container_with_mode(
            mode=mode,
            remove_boilerplate=remove_boilerplate,
            drop_short_blocks=drop_short_blocks,
            entity_types=list(entity_type) if entity_type else None,
            allow_digits=allow_digits,
            allow_lower_single=allow_lower_single,
            edge_similarity_threshold=edge_sim_threshold,
            extractor=extractor,
            embedder_model=embedder_model,
        )
        container.state.clear()
        errors: List[str] = []

        # Step 1: Ingest files
        if paths:
            click.echo("Ingesting files...")
            cmd = IngestFilesCommand(
                paths=[Path(p) for p in paths],
                no_ocr=no_ocr,
                no_asr=no_asr,
            )
            result = await container.ingest_service.ingest_files(cmd)
            container.state.documents.extend(result.documents)
            errors.extend(result.errors)
            click.echo(f"  Ingested {len(result.documents)} documents from files")

        # Step 2: Ingest URLs
        if urls or seed_url:
            click.echo("Ingesting URLs...")
            cmd = IngestUrlsCommand(
                urls=list(urls) if urls else None,
                seed_url=seed_url,
                crawl=crawl,
            )
            result = await container.ingest_service.ingest_urls(cmd)
            container.state.documents.extend(result.documents)
            errors.extend(result.errors)
            click.echo(f"  Ingested {len(result.documents)} documents from URLs")

        if not container.state.documents:
            click.echo("No documents ingested. Provide paths or URLs.", err=True)
            sys.exit(1)

        # Step 3: Process
        click.echo("Processing documents...")
        cmd = ProcessCommand(
            documents=container.state.documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedder_model=embedder_model,
            num_topics=num_topics,
        )
        result = await container.process_service.process(cmd)
        container.state.documents = result.documents
        container.state.chunks = result.chunks
        container.state.topics = result.topics
        errors.extend(result.errors)
        click.echo(f"  {len(result.chunks)} chunks, {len(result.topics)} topics")

        # Step 4: Enrich
        if extract_entities:
            click.echo("Extracting entities...")
            cmd = EnrichCommand(
                documents=container.state.documents,
                chunks=container.state.chunks,
                topics=container.state.topics,
                build_edges=build_edges,
            )
            result = await container.enrich_service.enrich(cmd)
            container.state.entities = result.entities
            container.state.edges = result.edges
            errors.extend(result.errors)
            click.echo(f"  {len(result.entities)} entities, {len(result.edges)} edges")

        # Step 5: Export
        click.echo("Exporting data...")
        cmd = ExportCommand(
            output_dir=Path(output_dir),
            documents=container.state.documents,
            chunks=container.state.chunks,
            topics=container.state.topics,
            entities=container.state.entities,
            edges=container.state.edges,
            format=export_format,
        )
        result = await container.export_service.export(cmd)
        errors.extend(result.errors)
        click.echo(f"  Exported to {result.output_dir}")

        # Step 6: Evaluate
        click.echo("Evaluating pipeline...")
        cmd = EvaluateCommand(
            documents=container.state.documents,
            chunks=container.state.chunks,
            topics=container.state.topics,
            entities=container.state.entities,
            edges=container.state.edges,
            output_dir=Path(output_dir),
        )
        result = await container.evaluate_service.evaluate(cmd)

        click.echo(f"\n{'=' * 50}")
        click.echo(f"Pipeline complete!")
        click.echo(f"  Documents: {len(container.state.documents)}")
        click.echo(f"  Chunks: {len(container.state.chunks)}")
        click.echo(f"  Topics: {len(container.state.topics)}")
        click.echo(f"  Entities: {len(container.state.entities)}")
        click.echo(f"  Edges: {len(container.state.edges)}")
        click.echo(f"  Score: {result.overall_score:.1f}")
        click.echo(f"  Output: {output_dir}")

        if errors:
            click.echo(f"\nErrors ({len(errors)}):")
            for error in errors[:5]:
                click.echo(f"  - {error}")
            if len(errors) > 5:
                click.echo(f"  ... and {len(errors) - 5} more")

    asyncio.run(_run())


@cli.command()
@click.option("--host", default="0.0.0.0", help="Host to bind to")
@click.option("--port", default=8000, help="Port to bind to")
@click.option("--reload", is_flag=True, help="Enable auto-reload")
def serve(host: str, port: int, reload: bool) -> None:
    """Start the FastAPI server."""
    try:
        import uvicorn
    except ImportError:
        click.echo("uvicorn not installed. Run: pip install uvicorn", err=True)
        sys.exit(1)

    click.echo(f"Starting server at http://{host}:{port}")
    click.echo(f"API docs at http://{host}:{port}/docs")

    uvicorn.run(
        "graphrag_core.interface.api:app",
        host=host,
        port=port,
        reload=reload,
    )


def main() -> None:
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
