"""Pytest configuration and fixtures."""

import os
import shutil
import tempfile
from pathlib import Path
from http.server import HTTPServer, SimpleHTTPRequestHandler
import threading

import pytest


@pytest.fixture
def test_data_dir():
    """Return path to test data directory."""
    return Path(__file__).parent / "data"


@pytest.fixture
def sample_txt(test_data_dir):
    """Return path to sample.txt."""
    return test_data_dir / "sample.txt"


@pytest.fixture
def sample_md(test_data_dir):
    """Return path to sample.md."""
    return test_data_dir / "sample.md"


@pytest.fixture
def sample_html(test_data_dir):
    """Return path to sample.html."""
    return test_data_dir / "sample.html"


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def sample_text_file(temp_dir):
    """Create a sample text file."""
    file_path = temp_dir / "sample.txt"
    file_path.write_text("This is a sample document for testing.\n\nIt has multiple paragraphs.\n\nAnd some content to process.")
    return file_path


@pytest.fixture
def sample_html_file(temp_dir):
    """Create a sample HTML file."""
    file_path = temp_dir / "sample.html"
    file_path.write_text("""
    <!DOCTYPE html>
    <html>
    <head><title>Test Page</title></head>
    <body>
        <h1>Main Heading</h1>
        <p>This is the main content of the page.</p>
        <p>It contains multiple paragraphs for testing.</p>
    </body>
    </html>
    """)
    return file_path


@pytest.fixture
def cache_dir(temp_dir):
    """Create a temporary cache directory."""
    cache = temp_dir / "cache"
    cache.mkdir()
    return cache


@pytest.fixture
def output_dir(temp_dir):
    """Create a temporary output directory."""
    out = temp_dir / "out"
    out.mkdir()
    return out


def make_handler_class(directory):
    """Create HTTP request handler class for given directory."""
    class TestHTTPRequestHandler(SimpleHTTPRequestHandler):
        """HTTP request handler for testing."""

        def translate_path(self, path):
            """Translate path to serve from test data directory."""
            from urllib.parse import unquote
            path = unquote(path)
            path = path.split("?", 1)[0]
            path = path.split("#", 1)[0]

            # Remove leading slash
            if path.startswith("/"):
                path = path[1:]

            return os.path.join(directory, path)

        def log_message(self, format, *args):
            """Suppress logging."""
            pass

    return TestHTTPRequestHandler


@pytest.fixture
def local_http_server(test_data_dir):
    """Start a local HTTP server serving test data."""
    handler_class = make_handler_class(str(test_data_dir))

    server = HTTPServer(("127.0.0.1", 0), handler_class)
    port = server.server_address[1]

    # Start server in background thread
    thread = threading.Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()

    yield f"http://127.0.0.1:{port}"

    server.shutdown()


# Skip markers for optional dependencies
def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line("markers", "requires_ocr: requires pytesseract and tesseract")
    config.addinivalue_line("markers", "requires_asr: requires whisper or faster-whisper")
    config.addinivalue_line("markers", "requires_spacy: requires spaCy with model")
    config.addinivalue_line("markers", "requires_sentence_transformers: requires sentence-transformers")
    config.addinivalue_line("markers", "requires_sklearn: requires scikit-learn")
    config.addinivalue_line("markers", "requires_pandas: requires pandas and pyarrow")
    config.addinivalue_line("markers", "requires_web: requires httpx and extraction libraries")


def pytest_collection_modifyitems(config, items):
    """Skip tests based on available dependencies."""
    skip_markers = {
        "requires_ocr": _check_ocr,
        "requires_asr": _check_asr,
        "requires_spacy": _check_spacy,
        "requires_sentence_transformers": _check_sentence_transformers,
        "requires_sklearn": _check_sklearn,
        "requires_pandas": _check_pandas,
        "requires_web": _check_web,
    }

    for item in items:
        for marker_name, check_func in skip_markers.items():
            if marker_name in [m.name for m in item.iter_markers()]:
                if not check_func():
                    item.add_marker(
                        pytest.mark.skip(reason=f"Missing dependency for {marker_name}")
                    )


def _check_ocr():
    """Check if OCR dependencies are available."""
    try:
        import pytesseract
        from PIL import Image
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _check_asr():
    """Check if ASR dependencies are available."""
    try:
        import whisper
        return True
    except ImportError:
        try:
            from faster_whisper import WhisperModel
            return True
        except ImportError:
            return False


def _check_spacy():
    """Check if spaCy is available."""
    try:
        import spacy
        spacy.load("en_core_web_sm")
        return True
    except Exception:
        return False


def _check_sentence_transformers():
    """Check if sentence-transformers is available."""
    try:
        from sentence_transformers import SentenceTransformer
        return True
    except ImportError:
        return False


def _check_sklearn():
    """Check if scikit-learn is available."""
    try:
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer
        return True
    except ImportError:
        return False


def _check_pandas():
    """Check if pandas and pyarrow are available."""
    try:
        import pandas
        import pyarrow
        return True
    except ImportError:
        return False


def _check_web():
    """Check if web dependencies are available."""
    try:
        import httpx
        return True
    except ImportError:
        return False
