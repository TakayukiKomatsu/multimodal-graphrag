"""Tests for FastAPI interface."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from graphrag_core.interface.api import create_app
from graphrag_core.interface.api.dependencies import reset_container


@pytest.fixture
def client():
    """Create test client."""
    reset_container()
    app = create_app()
    with TestClient(app) as client:
        yield client


class TestHealthEndpoint:
    """Tests for health endpoint."""

    def test_health_check(self, client):
        """Test health check returns healthy."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "timestamp" in data


class TestStatsEndpoint:
    """Tests for stats endpoint."""

    def test_stats_empty(self, client):
        """Test stats with no data."""
        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert data["document_count"] == 0
        assert data["chunk_count"] == 0
        assert data["topic_count"] == 0
        assert data["entity_count"] == 0
        assert data["edge_count"] == 0


class TestIngestEndpoint:
    """Tests for ingest endpoints."""

    def test_ingest_files_missing_paths(self, client):
        """Test ingest files with missing paths."""
        response = client.post("/ingest/files", json={"paths": ["/nonexistent/file.txt"]})
        assert response.status_code == 200
        data = response.json()
        assert data["document_count"] == 0
        assert len(data["errors"]) > 0


class TestProcessEndpoint:
    """Tests for process endpoint."""

    def test_process_no_documents(self, client):
        """Test process with no documents returns error."""
        response = client.post("/process", json={})
        assert response.status_code == 400
        assert "No documents" in response.json()["detail"]


class TestEnrichEndpoint:
    """Tests for enrich endpoint."""

    def test_enrich_no_chunks(self, client):
        """Test enrich with no chunks returns error."""
        response = client.post("/enrich", json={})
        assert response.status_code == 400
        assert "No chunks" in response.json()["detail"]


class TestExportEndpoint:
    """Tests for export endpoint."""

    def test_export_no_data(self, client, temp_dir):
        """Test export with no data returns error."""
        response = client.post("/export", json={"output_dir": str(temp_dir)})
        assert response.status_code == 400
        assert "No data" in response.json()["detail"]


class TestEvaluateEndpoint:
    """Tests for evaluate endpoint."""

    def test_evaluate_no_data(self, client):
        """Test evaluate with no data returns error."""
        response = client.post("/evaluate", json={})
        assert response.status_code == 400
        assert "No data" in response.json()["detail"]
