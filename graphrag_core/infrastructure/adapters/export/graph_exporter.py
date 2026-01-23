"""Graph exporter adapter."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from graphrag_core.domain.ports.outbound import GraphExporterPort

if TYPE_CHECKING:
    from graphrag_core.domain.entities import Document, Chunk, Topic, Entity, GraphEdge

logger = logging.getLogger(__name__)


class JSONEncoder(json.JSONEncoder):
    """Custom JSON encoder for domain objects."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, UUID):
            return str(obj)
        return super().default(obj)


class JsonlGraphExporter(GraphExporterPort):
    """Adapter for exporting graph data to JSONL format."""

    async def export_jsonl(
        self,
        output_dir: Path,
        documents: list[Document],
        chunks: list[Chunk],
        topics: list[Topic],
        entities: list[Entity],
        edges: list[GraphEdge],
    ) -> dict[str, Path]:
        """Export data to JSONL files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        files: dict[str, Path] = {}

        # Export documents
        if documents:
            doc_path = output_dir / "documents.jsonl"
            with open(doc_path, "w") as f:
                for doc in documents:
                    record = {
                        "id": str(doc.id),
                        "source_path": doc.source_path,
                        "modality": doc.modality.value,
                        "raw_text_length": len(doc.raw_text),
                        "cleaned_text_length": len(doc.cleaned_text),
                        "metadata": asdict(doc.metadata),
                        "created_at": doc.created_at.isoformat(),
                    }
                    if doc.web_metadata:
                        record["web_metadata"] = asdict(doc.web_metadata)
                    f.write(json.dumps(record, cls=JSONEncoder) + "\n")
            files["documents"] = doc_path
            logger.debug(f"Exported {len(documents)} documents to {doc_path}")

        # Export chunks
        if chunks:
            chunk_path = output_dir / "chunks.jsonl"
            with open(chunk_path, "w") as f:
                for chunk in chunks:
                    record = {
                        "id": str(chunk.id),
                        "document_id": str(chunk.document_id),
                        "text": chunk.text,
                        "embedding": chunk.embedding,
                        "topic_id": str(chunk.topic_id) if chunk.topic_id else None,
                        "source_pointer": asdict(chunk.source_pointer),
                    }
                    f.write(json.dumps(record, cls=JSONEncoder) + "\n")
            files["chunks"] = chunk_path
            logger.debug(f"Exported {len(chunks)} chunks to {chunk_path}")

        # Export topics
        if topics:
            topic_path = output_dir / "topics.jsonl"
            with open(topic_path, "w") as f:
                for topic in topics:
                    record = {
                        "id": str(topic.id),
                        "label": topic.label,
                        "keywords": topic.keywords,
                        "representative_text": topic.representative_text,
                        "centroid": topic.centroid,
                        "chunk_ids": topic.chunk_ids,
                        "chunk_count": topic.chunk_count,
                    }
                    f.write(json.dumps(record, cls=JSONEncoder) + "\n")
            files["topics"] = topic_path
            logger.debug(f"Exported {len(topics)} topics to {topic_path}")

        # Export entities
        if entities:
            entity_path = output_dir / "entities.jsonl"
            with open(entity_path, "w") as f:
                for entity in entities:
                    record = {
                        "id": str(entity.id),
                        "name": entity.name,
                        "normalized_name": entity.normalized_name,
                        "entity_type": entity.entity_type.value,
                        "confidence": entity.confidence,
                        "aliases": entity.aliases,
                        "occurrences_count": entity.occurrences_count,
                        "chunk_ids": [str(cid) for cid in entity.chunk_ids],
                    }
                    f.write(json.dumps(record, cls=JSONEncoder) + "\n")
            files["entities"] = entity_path
            logger.debug(f"Exported {len(entities)} entities to {entity_path}")

        # Export edges
        if edges:
            edge_path = output_dir / "edges.jsonl"
            with open(edge_path, "w") as f:
                from uuid import uuid4
                for edge in edges:
                    record = {
                        "id": str(uuid4()),
                        "source_id": str(edge.source_id),
                        "target_id": str(edge.target_id),
                        "edge_type": edge.edge_type.value,
                        "weight": edge.weight,
                        "properties": edge.properties,
                    }
                    f.write(json.dumps(record, cls=JSONEncoder) + "\n")
            files["edges"] = edge_path
            logger.debug(f"Exported {len(edges)} edges to {edge_path}")

        return files

    async def export_parquet(
        self,
        output_dir: Path,
        documents: list[Document],
        chunks: list[Chunk],
        topics: list[Topic],
        entities: list[Entity],
        edges: list[GraphEdge],
    ) -> dict[str, Path]:
        """Export data to Parquet files."""
        try:
            import pandas as pd
        except ImportError:
            logger.error("pandas not available for parquet export")
            raise RuntimeError("pandas required for parquet export")

        output_dir.mkdir(parents=True, exist_ok=True)
        files: dict[str, Path] = {}

        # Export documents
        if documents:
            doc_path = output_dir / "documents.parquet"
            records = [
                {
                    "id": str(doc.id),
                    "source_path": doc.source_path,
                    "modality": doc.modality.value,
                    "raw_text": doc.raw_text,
                    "cleaned_text": doc.cleaned_text,
                    "created_at": doc.created_at,
                }
                for doc in documents
            ]
            pd.DataFrame(records).to_parquet(doc_path, index=False)
            files["documents"] = doc_path

        # Export chunks
        if chunks:
            chunk_path = output_dir / "chunks.parquet"
            records = [
                {
                    "id": str(chunk.id),
                    "document_id": str(chunk.document_id),
                    "text": chunk.text,
                    "topic_id": str(chunk.topic_id) if chunk.topic_id else None,
                    "start_char": chunk.source_pointer.start_char,
                    "end_char": chunk.source_pointer.end_char,
                }
                for chunk in chunks
            ]
            pd.DataFrame(records).to_parquet(chunk_path, index=False)
            files["chunks"] = chunk_path

            # Export embeddings separately (large arrays)
            if any(c.embedding for c in chunks):
                import numpy as np
                embeddings = np.array([c.embedding or [] for c in chunks])
                emb_path = output_dir / "embeddings.npy"
                np.save(emb_path, embeddings)
                files["embeddings"] = emb_path

        # Export topics
        if topics:
            topic_path = output_dir / "topics.parquet"
            records = [
                {
                    "id": str(topic.id),
                    "label": topic.label,
                    "keywords": json.dumps(topic.keywords),
                    "representative_text": topic.representative_text,
                    "chunk_count": topic.chunk_count,
                }
                for topic in topics
            ]
            pd.DataFrame(records).to_parquet(topic_path, index=False)
            files["topics"] = topic_path

        # Export entities
        if entities:
            entity_path = output_dir / "entities.parquet"
            records = [
                {
                    "id": str(entity.id),
                    "name": entity.name,
                    "normalized_name": entity.normalized_name,
                    "entity_type": entity.entity_type.value,
                    "confidence": entity.confidence,
                    "chunk_ids": json.dumps([str(cid) for cid in entity.chunk_ids]),
                }
                for entity in entities
            ]
            pd.DataFrame(records).to_parquet(entity_path, index=False)
            files["entities"] = entity_path

        # Export edges
        if edges:
            from uuid import uuid4
            edge_path = output_dir / "edges.parquet"
            records = [
                {
                    "id": str(uuid4()),
                    "source_id": str(edge.source_id),
                    "target_id": str(edge.target_id),
                    "edge_type": edge.edge_type.value,
                    "weight": edge.weight,
                }
                for edge in edges
            ]
            pd.DataFrame(records).to_parquet(edge_path, index=False)
            files["edges"] = edge_path

        return files

    async def generate_manifest(
        self,
        output_dir: Path,
        files: dict[str, Path],
        config: dict[str, Any],
    ) -> Path:
        """Generate manifest file with export metadata."""
        manifest = {
            "created_at": datetime.now().isoformat(),
            "files": {k: str(v.name) for k, v in files.items()},
            "config": config,
            "version": "1.0",
        }

        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))

        logger.info(f"Generated manifest at {manifest_path}")
        return manifest_path
