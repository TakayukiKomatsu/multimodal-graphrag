"""Ingestor adapters."""

from __future__ import annotations

from .text_ingestor import TextIngestor
from .pdf_ingestor import PdfIngestor
from .image_ingestor import ImageIngestor
from .audio_ingestor import AudioIngestor
from .web_ingestor import WebIngestor, ExtractorType
from .crawler import WebCrawler

__all__ = [
    "TextIngestor",
    "PdfIngestor",
    "ImageIngestor",
    "AudioIngestor",
    "WebIngestor",
    "ExtractorType",
    "WebCrawler",
]
