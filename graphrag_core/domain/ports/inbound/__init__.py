"""Inbound ports - Use case interfaces."""

from .ingest_use_case import IngestUseCase, IngestFilesCommand, IngestUrlsCommand, IngestResult
from .process_use_case import ProcessUseCase, ProcessCommand, ProcessResult
from .enrich_use_case import EnrichUseCase, EnrichCommand, EnrichResult
from .export_use_case import ExportUseCase, ExportCommand, ExportResult
from .evaluate_use_case import EvaluateUseCase, EvaluateCommand, EvaluateResult
from .qa_use_case import QAUseCase, QACommand, QAResult

__all__ = [
    # Ingest
    "IngestUseCase",
    "IngestFilesCommand",
    "IngestUrlsCommand",
    "IngestResult",
    # Process
    "ProcessUseCase",
    "ProcessCommand",
    "ProcessResult",
    # Enrich
    "EnrichUseCase",
    "EnrichCommand",
    "EnrichResult",
    # Export
    "ExportUseCase",
    "ExportCommand",
    "ExportResult",
    # Evaluate
    "EvaluateUseCase",
    "EvaluateCommand",
    "EvaluateResult",
    # QA
    "QAUseCase",
    "QACommand",
    "QAResult",
]
