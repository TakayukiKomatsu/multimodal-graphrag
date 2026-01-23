"""Export use case implementation."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from graphrag_core.domain.ports.inbound import (
    ExportUseCase,
    ExportCommand,
    ExportResult,
)

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import GraphExporterPort

logger = logging.getLogger(__name__)


class ExportService(ExportUseCase):
    """Service implementation for data export."""

    def __init__(self, exporter: GraphExporterPort) -> None:
        """Initialize export service.

        Args:
            exporter: Port for exporting graph data.
        """
        self._exporter = exporter

    async def export(self, command: ExportCommand) -> ExportResult:
        """Export data to files."""
        errors: list[str] = []

        # Ensure output directory exists
        command.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Export based on format
            if command.format == "parquet":
                files = await self._exporter.export_parquet(
                    output_dir=command.output_dir,
                    documents=command.documents,
                    chunks=command.chunks,
                    topics=command.topics,
                    entities=command.entities,
                    edges=command.edges,
                )
            else:  # Default to jsonl
                files = await self._exporter.export_jsonl(
                    output_dir=command.output_dir,
                    documents=command.documents,
                    chunks=command.chunks,
                    topics=command.topics,
                    entities=command.entities,
                    edges=command.edges,
                )

            # Generate manifest
            manifest_path = await self._exporter.generate_manifest(
                output_dir=command.output_dir,
                files=files,
                config=command.config,
            )

            manifest = {
                "format": command.format,
                "files": {k: str(v) for k, v in files.items()},
                "manifest_path": str(manifest_path),
            }

            logger.info(f"Export complete: {len(files)} files written to {command.output_dir}")

            return ExportResult(
                output_dir=command.output_dir,
                files=files,
                manifest=manifest,
                errors=errors,
            )

        except Exception as e:
            logger.exception("Error exporting data")
            errors.append(f"Error exporting data: {e}")
            return ExportResult(
                output_dir=command.output_dir,
                files={},
                manifest={},
                errors=errors,
            )
