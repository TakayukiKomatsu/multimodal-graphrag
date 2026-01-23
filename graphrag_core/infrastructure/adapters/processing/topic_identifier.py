"""Topic identifier adapter."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from graphrag_core.domain.entities import Chunk, Topic
from graphrag_core.domain.ports.outbound import TopicIdentifierPort

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


def _get_numpy():
    """Lazy load numpy."""
    try:
        import numpy as np

        return np
    except ImportError:
        raise RuntimeError("numpy is required for topic identification")


class ClusterTopicIdentifier(TopicIdentifierPort):
    """Adapter for topic identification using clustering."""

    def __init__(
        self,
        method: str = "kmeans",
        min_cluster_size: int = 3,
    ) -> None:
        """Initialize topic identifier.

        Args:
            method: Clustering method (kmeans, hdbscan, or agglomerative).
            min_cluster_size: Minimum cluster size for HDBSCAN.
        """
        self._method = method
        self._min_cluster_size = min_cluster_size

    async def identify(
        self,
        chunks: list[Chunk],
        num_topics: int | None = None,
    ) -> tuple[list[Topic], list[Chunk]]:
        """Identify topics from chunks."""
        if not chunks:
            return [], chunks

        # Get embeddings
        embeddings = [c.embedding for c in chunks if c.embedding]
        if not embeddings:
            logger.warning("No embeddings available for topic identification")
            return [], chunks

        np = _get_numpy()
        X = np.array(embeddings)

        # Determine number of clusters
        if num_topics is None:
            num_topics = max(2, min(len(chunks) // 10, 20))

        num_topics = max(1, min(num_topics, len(X)))

        # Perform clustering
        labels = self._cluster(X, num_topics)

        # Create topics from clusters
        topics: list[Topic] = []
        unique_labels = set(labels)

        for label in unique_labels:
            if label == -1:  # Noise cluster from HDBSCAN
                continue

            # Find chunks in this cluster
            cluster_indices = [i for i, l in enumerate(labels) if l == label]
            cluster_embeddings = X[cluster_indices]

            # Compute centroid
            centroid = cluster_embeddings.mean(axis=0).tolist()

            # Get representative keywords (simplified - just use first chunk's text)
            representative_text = chunks[cluster_indices[0]].text[:200]
            keywords = self._extract_keywords(representative_text)

            topic = Topic(
                id=str(uuid4()),
                label=f"topic_{label}",
                keywords=keywords,
                centroid=centroid,
                chunk_ids=[str(chunks[i].id) for i in cluster_indices],
                chunk_count=len(cluster_indices),
                representative_text=representative_text,
            )
            topics.append(topic)

        # Assign topic IDs to chunks
        for i, label in enumerate(labels):
            if label != -1 and i < len(chunks):
                # Find matching topic
                for topic in topics:
                    if topic.label == f"topic_{label}":
                        chunks[i].topic_id = topic.id
                        break

        logger.info(f"Identified {len(topics)} topics from {len(chunks)} chunks")
        return topics, chunks

    def _cluster(self, X: Any, n_clusters: int) -> list[int]:
        """Perform clustering on embeddings."""
        if n_clusters <= 1 or len(X) <= 1:
            return [0] * len(X)

        if self._method == "kmeans":
            return self._kmeans(X, n_clusters)
        elif self._method == "hdbscan":
            return self._hdbscan(X)
        elif self._method == "agglomerative":
            return self._agglomerative(X, n_clusters)
        else:
            return self._kmeans(X, n_clusters)

    def _kmeans(self, X: Any, n_clusters: int) -> list[int]:
        """K-means clustering."""
        try:
            from sklearn.cluster import KMeans

            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            return model.fit_predict(X).tolist()
        except ImportError:
            logger.error("sklearn not available for clustering")
            return [0] * len(X)

    def _hdbscan(self, X: Any) -> list[int]:
        """HDBSCAN clustering."""
        try:
            import hdbscan

            model = hdbscan.HDBSCAN(min_cluster_size=self._min_cluster_size)
            return model.fit_predict(X).tolist()
        except ImportError:
            logger.warning("hdbscan not available, falling back to kmeans")
            return self._kmeans(X, max(2, len(X) // 10))

    def _agglomerative(self, X: Any, n_clusters: int) -> list[int]:
        """Agglomerative clustering."""
        try:
            from sklearn.cluster import AgglomerativeClustering

            model = AgglomerativeClustering(n_clusters=n_clusters)
            return model.fit_predict(X).tolist()
        except ImportError:
            logger.error("sklearn not available for clustering")
            return [0] * len(X)

    def _extract_keywords(self, text: str, max_keywords: int = 5) -> list[str]:
        """Extract keywords from text (simplified)."""
        import re

        # Simple keyword extraction: take most frequent meaningful words
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())

        # Filter common stop words (simplified list)
        stop_words = {
            "the",
            "and",
            "for",
            "are",
            "but",
            "not",
            "you",
            "all",
            "can",
            "her",
            "was",
            "one",
            "our",
            "out",
            "has",
            "have",
            "been",
            "this",
            "that",
            "with",
            "from",
            "they",
            "will",
            "would",
            "there",
            "their",
        }
        words = [w for w in words if w not in stop_words]

        # Count frequencies
        from collections import Counter

        counts = Counter(words)

        return [word for word, _ in counts.most_common(max_keywords)]
