"""Web page ingestor adapter."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from html import unescape
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from graphrag_core.domain.entities import Document, Modality, WebMetadata
from graphrag_core.domain.ports.outbound import WebIngestorPort

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import CachePort

logger = logging.getLogger(__name__)


class WebIngestor(WebIngestorPort):
    """Adapter for ingesting web pages."""

    def __init__(
        self,
        cache: CachePort | None = None,
        user_agent: str = "GraphRAG-Crawler/1.0",
        timeout: float = 30.0,
    ) -> None:
        """Initialize web ingestor.

        Args:
            cache: Optional cache for web content.
            user_agent: User agent string for requests.
            timeout: Request timeout in seconds.
        """
        self._cache = cache
        self._user_agent = user_agent
        self._timeout = timeout
        self._httpx = None
        self._trafilatura = None
        self._bs4 = None

    def _get_httpx(self):
        """Lazy load httpx."""
        if self._httpx is None:
            try:
                import httpx
                self._httpx = httpx
            except ImportError:
                logger.warning("httpx not available")
        return self._httpx

    def _get_trafilatura(self):
        """Lazy load trafilatura."""
        if self._trafilatura is None:
            try:
                import trafilatura
                self._trafilatura = trafilatura
            except ImportError:
                logger.warning("trafilatura not available")
        return self._trafilatura

    def _get_bs4(self):
        """Lazy load BeautifulSoup."""
        if self._bs4 is None:
            try:
                from bs4 import BeautifulSoup
                self._bs4 = BeautifulSoup
            except ImportError:
                logger.warning("beautifulsoup4 not available")
        return self._bs4

    def supports(self, source: str | Path) -> bool:
        """Check if this ingestor supports the given source."""
        if isinstance(source, Path):
            return source.suffix.lower() in {".html", ".htm"}
        return source.startswith(("http://", "https://"))

    async def ingest(self, source: str | Path) -> Document:
        """Ingest a web page or HTML file."""
        if isinstance(source, Path):
            # Local HTML file
            html_content = source.read_text(encoding="utf-8", errors="replace")
            text = self._extract_text(html_content)
            return Document(
                source_path=str(source),
                modality=Modality.WEB,
                raw_text=text,
            )

        return await self.ingest_url(source)

    async def ingest_url(self, url: str) -> Document:
        """Ingest a single web page."""
        logger.debug(f"Ingesting URL: {url}")

        # Check cache first
        if self._cache:
            cached = await self._cache.get_web(url)
            if cached:
                logger.debug(f"Using cached content for {url}")
                return Document(
                    source_path=url,
                    modality=Modality.WEB,
                    raw_text=cached,
                    web_metadata=WebMetadata(
                        url=url,
                        fetched_at=datetime.now(),
                        status_code=200,
                    ),
                )

        # Fetch the page
        httpx = self._get_httpx()
        if not httpx:
            raise RuntimeError("httpx not available for web fetching")

        async with httpx.AsyncClient(
            headers={"User-Agent": self._user_agent},
            timeout=self._timeout,
            follow_redirects=True,
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
            html_content = response.text

        # Extract text and metadata
        text = self._extract_text(html_content)
        title = self._extract_title(html_content)

        web_metadata = WebMetadata(
            url=url,
            fetched_at=datetime.now(),
            status_code=response.status_code,
            title=title,
        )

        # Cache result
        if self._cache and text:
            await self._cache.set_web(url, text)

        return Document(
            source_path=url,
            modality=Modality.WEB,
            raw_text=text,
            web_metadata=web_metadata,
        )

    def _extract_text(self, html: str) -> str:
        """Extract main text content from HTML."""
        # Try trafilatura first (best for article extraction)
        trafilatura = self._get_trafilatura()
        if trafilatura:
            try:
                text = trafilatura.extract(html)
                if text:
                    return text
            except Exception as e:
                logger.warning(f"trafilatura extraction failed: {e}")

        # Fall back to BeautifulSoup
        BeautifulSoup = self._get_bs4()
        if BeautifulSoup:
            try:
                soup = BeautifulSoup(html, "html.parser")

                # Remove script and style elements
                for element in soup(["script", "style", "nav", "footer", "header"]):
                    element.decompose()

                text = soup.get_text(separator="\n")
                # Clean up whitespace
                lines = (line.strip() for line in text.splitlines())
                text = "\n".join(line for line in lines if line)
                return text
            except Exception as e:
                logger.warning(f"BeautifulSoup extraction failed: {e}")

        # Basic regex fallback - strip HTML tags
        return self._strip_html(html)

    def _strip_html(self, html: str) -> str:
        """Strip HTML tags using regex (basic fallback)."""
        # Remove script and style content
        html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL | re.IGNORECASE)
        # Remove HTML comments
        html = re.sub(r'<!--.*?-->', '', html, flags=re.DOTALL)
        # Remove all HTML tags
        html = re.sub(r'<[^>]+>', ' ', html)
        # Decode HTML entities
        html = unescape(html)
        # Clean up whitespace
        lines = (line.strip() for line in html.splitlines())
        text = '\n'.join(line for line in lines if line)
        # Collapse multiple spaces
        text = re.sub(r' +', ' ', text)
        return text.strip()

    def _extract_title(self, html: str) -> str | None:
        """Extract page title from HTML."""
        BeautifulSoup = self._get_bs4()
        if BeautifulSoup:
            try:
                soup = BeautifulSoup(html, "html.parser")
                title_tag = soup.find("title")
                if title_tag:
                    return title_tag.get_text().strip()
            except Exception:
                pass

        # Regex fallback
        match = re.search(r'<title[^>]*>(.*?)</title>', html, re.IGNORECASE | re.DOTALL)
        if match:
            return unescape(match.group(1)).strip()
        return None
