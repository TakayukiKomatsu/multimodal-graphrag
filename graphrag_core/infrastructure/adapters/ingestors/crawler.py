"""Web crawler adapter."""

from __future__ import annotations

import asyncio
import logging
import re
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

from graphrag_core.domain.entities import Document
from graphrag_core.domain.ports.outbound import CrawlerPort

if TYPE_CHECKING:
    from graphrag_core.domain.ports.outbound import WebIngestorPort, CachePort

logger = logging.getLogger(__name__)


@dataclass
class CrawlTask:
    """Task for crawling a URL."""

    url: str
    depth: int


class WebCrawler(CrawlerPort):
    """Adapter for web crawling."""

    def __init__(
        self,
        web_ingestor: WebIngestorPort,
        cache: CachePort | None = None,
        user_agent: str = "GraphRAG-Crawler/1.0",
        delay: float = 1.0,
    ) -> None:
        """Initialize web crawler.

        Args:
            web_ingestor: Ingestor for fetching individual pages.
            cache: Optional cache for robots.txt and content.
            user_agent: User agent string for requests.
            delay: Delay between requests in seconds.
        """
        self._web_ingestor = web_ingestor
        self._cache = cache
        self._user_agent = user_agent
        self._delay = delay
        self._robots_cache: dict[str, RobotFileParser] = {}

    async def crawl(
        self,
        seed_url: str,
        max_depth: int = 2,
        max_pages: int = 50,
        same_domain_only: bool = True,
        respect_robots: bool = True,
        include_pattern: str | None = None,
        exclude_pattern: str | None = None,
    ) -> list[Document]:
        """Crawl from seed URL and return discovered documents."""
        logger.info(f"Starting crawl from {seed_url}, max_depth={max_depth}, max_pages={max_pages}")

        documents: list[Document] = []
        visited: set[str] = set()
        queue: deque[CrawlTask] = deque([CrawlTask(url=seed_url, depth=0)])

        seed_domain = urlparse(seed_url).netloc

        include_re = re.compile(include_pattern) if include_pattern else None
        exclude_re = re.compile(exclude_pattern) if exclude_pattern else None

        while queue and len(documents) < max_pages:
            task = queue.popleft()

            if task.url in visited:
                continue

            # Check domain constraint
            url_domain = urlparse(task.url).netloc
            if same_domain_only and url_domain != seed_domain:
                continue

            # Check include/exclude patterns
            if include_re and not include_re.search(task.url):
                continue
            if exclude_re and exclude_re.search(task.url):
                continue

            # Check robots.txt
            if respect_robots and not await self._can_fetch(task.url):
                logger.debug(f"Blocked by robots.txt: {task.url}")
                continue

            visited.add(task.url)

            try:
                # Fetch page
                doc = await self._web_ingestor.ingest_url(task.url)
                documents.append(doc)
                logger.debug(f"Crawled: {task.url} (depth={task.depth})")

                # Extract and queue links if not at max depth
                if task.depth < max_depth:
                    links = await self._extract_links(task.url, doc.raw_text)
                    for link in links:
                        if link not in visited:
                            queue.append(CrawlTask(url=link, depth=task.depth + 1))

                # Rate limiting
                await asyncio.sleep(self._delay)

            except Exception as e:
                logger.warning(f"Failed to crawl {task.url}: {e}")

        logger.info(f"Crawl complete: {len(documents)} pages crawled")
        return documents

    async def _can_fetch(self, url: str) -> bool:
        """Check if URL can be fetched according to robots.txt."""
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

        if robots_url not in self._robots_cache:
            rp = RobotFileParser()
            try:
                rp.set_url(robots_url)
                rp.read()
                self._robots_cache[robots_url] = rp
            except Exception:
                # If robots.txt can't be fetched, allow all
                return True

        return self._robots_cache[robots_url].can_fetch(self._user_agent, url)

    async def _extract_links(self, base_url: str, html: str) -> list[str]:
        """Extract links from HTML content."""
        links: list[str] = []

        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")

            for a_tag in soup.find_all("a", href=True):
                href = a_tag["href"]

                # Skip anchors, javascript, mailto, etc.
                if href.startswith(("#", "javascript:", "mailto:", "tel:")):
                    continue

                # Convert relative URLs to absolute
                absolute_url = urljoin(base_url, href)

                # Only include http/https URLs
                if absolute_url.startswith(("http://", "https://")):
                    # Remove fragments
                    absolute_url = absolute_url.split("#")[0]
                    links.append(absolute_url)

        except ImportError:
            # Fall back to regex if BeautifulSoup not available
            href_pattern = re.compile(r'href=["\']([^"\']+)["\']')
            for match in href_pattern.finditer(html):
                href = match.group(1)
                if not href.startswith(("#", "javascript:", "mailto:", "tel:")):
                    absolute_url = urljoin(base_url, href)
                    if absolute_url.startswith(("http://", "https://")):
                        links.append(absolute_url.split("#")[0])

        return list(set(links))  # Deduplicate
