"""Web page ingestor adapter."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from html import unescape
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from graphrag_core.domain.entities import Document, Modality, WebMetadata
from graphrag_core.domain.ports.outbound import WebIngestorPort

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import CachePort

logger = logging.getLogger(__name__)


class ExtractorType(str, Enum):
    """Extractor type for web content."""

    TRAFILATURA = "trafilatura"
    READABILITY = "readability"
    BEAUTIFULSOUP = "beautifulsoup"
    REGEX = "regex"
    AUTO = "auto"


@dataclass
class PageProfile:
    """Detected page characteristics for extractor selection."""

    is_article: bool = False
    is_listing: bool = False
    is_forum: bool = False
    is_docs: bool = False
    is_social: bool = False
    has_main_content: bool = False
    script_ratio: float = 0.0
    link_density: float = 0.0
    recommended_extractor: ExtractorType = ExtractorType.TRAFILATURA


class WebIngestor(WebIngestorPort):
    """Adapter for ingesting web pages."""

    def __init__(
        self,
        cache: CachePort | None = None,
        user_agent: str = "GraphRAG-Crawler/1.0",
        timeout: float = 30.0,
        extractor: ExtractorType = ExtractorType.AUTO,
    ) -> None:
        """Initialize web ingestor.

        Args:
            cache: Optional cache for web content.
            user_agent: User agent string for requests.
            timeout: Request timeout in seconds.
            extractor: Extraction strategy (auto = domain-aware selection).
        """
        self._cache = cache
        self._user_agent = user_agent
        self._timeout = timeout
        self._extractor = extractor
        self._httpx = None
        self._trafilatura = None
        self._readability = None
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

    def _get_readability(self):
        """Lazy load readability-lxml."""
        if self._readability is None:
            try:
                from readability import Document as ReadabilityDoc

                self._readability = ReadabilityDoc
            except ImportError:
                logger.warning("readability-lxml not available")
        return self._readability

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
            text = self._extract_text(html_content, url=str(source))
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
        text = self._extract_text(html_content, url=url)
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

    def _profile_page(self, html: str, url: str) -> PageProfile:
        """Analyze page characteristics to select best extractor."""
        profile = PageProfile()
        html_lower = html.lower()
        parsed = urlparse(url)
        domain = parsed.netloc.lower()

        # Domain-based heuristics
        doc_domains = ("docs.", "documentation.", "wiki.", "readme.", "rtfd.", "sphinx")
        forum_domains = ("forum.", "discuss.", "community.", "reddit.com", "stackexchange")
        social_domains = ("twitter.com", "x.com", "facebook.com", "linkedin.com", "instagram")
        listing_domains = ("github.com/search", "news.ycombinator", "producthunt.com")

        if any(d in domain for d in doc_domains):
            profile.is_docs = True
            profile.recommended_extractor = ExtractorType.BEAUTIFULSOUP
        elif any(d in domain for d in forum_domains):
            profile.is_forum = True
            profile.recommended_extractor = ExtractorType.READABILITY
        elif any(d in domain for d in social_domains):
            profile.is_social = True
            profile.recommended_extractor = ExtractorType.BEAUTIFULSOUP
        elif any(d in domain for d in listing_domains):
            profile.is_listing = True
            profile.recommended_extractor = ExtractorType.BEAUTIFULSOUP

        # Content-based heuristics
        article_signals = (
            "<article",
            'class="post"',
            'class="entry"',
            'class="content"',
            'itemprop="articleBody"',
            'property="og:type" content="article"',
        )
        if any(sig in html_lower for sig in article_signals):
            profile.is_article = True
            if not profile.is_docs:
                profile.recommended_extractor = ExtractorType.TRAFILATURA

        # Check for main content area
        main_signals = ("<main", 'role="main"', 'id="content"', 'class="main"')
        profile.has_main_content = any(sig in html_lower for sig in main_signals)

        # Script ratio (heavy JS = likely SPA, may need different handling)
        script_len = sum(len(m) for m in re.findall(r"<script[^>]*>.*?</script>", html, re.DOTALL))
        total_len = len(html) or 1
        profile.script_ratio = script_len / total_len

        # Link density (high = likely navigation/listing page)
        link_count = html_lower.count("<a ")
        text_len = len(re.sub(r"<[^>]+>", "", html)) or 1
        profile.link_density = link_count / (text_len / 100)

        # Adjust for high link density (listing pages)
        if profile.link_density > 5 and not profile.is_article:
            profile.is_listing = True
            profile.recommended_extractor = ExtractorType.BEAUTIFULSOUP

        logger.debug(
            f"Page profile for {url}: article={profile.is_article}, "
            f"docs={profile.is_docs}, listing={profile.is_listing}, "
            f"forum={profile.is_forum}, extractor={profile.recommended_extractor}"
        )
        return profile

    def _extract_text(self, html: str, url: str = "") -> str:
        """Extract main text content from HTML using domain-aware strategy."""
        # Determine extractor to use
        if self._extractor == ExtractorType.AUTO:
            profile = self._profile_page(html, url)
            extractor = profile.recommended_extractor
        else:
            extractor = self._extractor

        # Try extractors in order based on selection
        extractors_order = self._get_extractor_order(extractor)

        for ext in extractors_order:
            text = self._try_extractor(html, ext)
            if text and len(text.strip()) > 100:
                logger.debug(f"Extraction succeeded with {ext.value}")
                return text

        # Final fallback
        return self._strip_html(html)

    def _get_extractor_order(self, primary: ExtractorType) -> list[ExtractorType]:
        """Get ordered list of extractors to try."""
        all_extractors = [
            ExtractorType.TRAFILATURA,
            ExtractorType.READABILITY,
            ExtractorType.BEAUTIFULSOUP,
        ]
        if primary in all_extractors:
            all_extractors.remove(primary)
            return [primary] + all_extractors
        return all_extractors

    def _try_extractor(self, html: str, extractor: ExtractorType) -> str | None:
        """Try a specific extractor."""
        if extractor == ExtractorType.TRAFILATURA:
            return self._extract_trafilatura(html)
        elif extractor == ExtractorType.READABILITY:
            return self._extract_readability(html)
        elif extractor == ExtractorType.BEAUTIFULSOUP:
            return self._extract_beautifulsoup(html)
        return None

    def _extract_trafilatura(self, html: str) -> str | None:
        """Extract using trafilatura."""
        trafilatura = self._get_trafilatura()
        if not trafilatura:
            return None
        try:
            text = trafilatura.extract(html, include_comments=False, include_tables=True)
            return text
        except Exception as e:
            logger.warning(f"trafilatura extraction failed: {e}")
            return None

    def _extract_readability(self, html: str) -> str | None:
        """Extract using readability-lxml."""
        ReadabilityDoc = self._get_readability()
        BeautifulSoup = self._get_bs4()
        if not ReadabilityDoc or not BeautifulSoup:
            return None
        try:
            doc = ReadabilityDoc(html)
            content_html = doc.summary()
            soup = BeautifulSoup(content_html, "html.parser")
            text = soup.get_text(separator="\n")
            lines = (line.strip() for line in text.splitlines())
            return "\n".join(line for line in lines if line)
        except Exception as e:
            logger.warning(f"readability extraction failed: {e}")
            return None

    def _extract_beautifulsoup(self, html: str) -> str | None:
        """Extract using BeautifulSoup with smart element removal."""
        BeautifulSoup = self._get_bs4()
        if not BeautifulSoup:
            return None
        try:
            soup = BeautifulSoup(html, "html.parser")

            # Remove script, style, and navigation elements
            for element in soup(["script", "style", "nav", "footer", "header", "aside"]):
                element.decompose()

            # Try to find main content area
            main = soup.find("main") or soup.find(role="main") or soup.find(id="content")
            if main:
                text = main.get_text(separator="\n")
            else:
                # Find article or largest content div
                article = soup.find("article")
                if article:
                    text = article.get_text(separator="\n")
                else:
                    text = soup.get_text(separator="\n")

            lines = (line.strip() for line in text.splitlines())
            return "\n".join(line for line in lines if line)
        except Exception as e:
            logger.warning(f"BeautifulSoup extraction failed: {e}")
            return None

    def _strip_html(self, html: str) -> str:
        """Strip HTML tags using regex (basic fallback)."""
        # Remove script and style content
        html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
        # Remove HTML comments
        html = re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)
        # Remove all HTML tags
        html = re.sub(r"<[^>]+>", " ", html)
        # Decode HTML entities
        html = unescape(html)
        # Clean up whitespace
        lines = (line.strip() for line in html.splitlines())
        text = "\n".join(line for line in lines if line)
        # Collapse multiple spaces
        text = re.sub(r" +", " ", text)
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
        match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
        if match:
            return unescape(match.group(1)).strip()
        return None
