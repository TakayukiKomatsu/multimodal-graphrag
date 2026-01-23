# GraphRAG Core

Multimodal ingestion and data preparation pipeline for GraphRAG with Clean/Hexagonal Architecture.

## Features

- **Multimodal Ingestion**: PDF, images, audio, text, and web content
- **Text Processing**: Cleaning, chunking, and embeddings
- **Topic Identification**: Clustering-based topic discovery
- **Entity Extraction**: NER with spaCy and regex fallback
- **Graph Export**: JSONL and Parquet formats
- **REST API**: FastAPI-based HTTP interface
- **CLI**: Command-line interface for pipeline execution

## Installation

### Using uv (recommended)

```bash
# Install with core dependencies
uv pip install -e .

# Install with all optional dependencies
uv pip install -e ".[all]"

# Install with specific features
uv pip install -e ".[ml,pdf,web,nlp]"

# Install dev dependencies
uv pip install -e ".[dev]"
```

### Using pip

```bash
pip install -e ".[all,dev]"
```

## Quick Start

### CLI

```bash
# Run full pipeline on files
graphrag run /path/to/documents --output-dir ./output

# Run on URLs
graphrag run --urls https://example.com -o ./output

# Start API server
graphrag serve --port 8000
```

### API

```bash
# Start the server
uvicorn graphrag_core.interface.api:app --reload

# API docs at http://localhost:8000/docs
```

### Python

```python
from graphrag_core.interface.api.dependencies import get_container

container = get_container()

# Ingest, process, enrich, export...
```

## Architecture

Clean/Hexagonal Architecture with four layers:

```
graphrag_core/
├── domain/           # Core business logic
│   ├── entities/     # Domain models (Document, Chunk, Topic, Entity, Edge)
│   └── ports/        # Interfaces (inbound use cases, outbound ports)
├── application/      # Use case implementations
│   └── use_cases/    # IngestService, ProcessService, etc.
├── infrastructure/   # External adapters
│   └── adapters/     # Ingestors, processors, exporters, cache
└── interface/        # Entry points
    ├── api/          # FastAPI routes and schemas
    └── cli.py        # Click CLI
```

## Optional Dependencies

| Extra | Description |
|-------|-------------|
| `ml` | Sentence transformers, scikit-learn |
| `pdf` | PDF processing |
| `ocr` | Image OCR |
| `asr` | Audio transcription |
| `web` | Web crawling |
| `nlp` | spaCy NER |
| `export` | Parquet export |
| `all` | Everything |
| `dev` | Development tools |

## License

MIT
