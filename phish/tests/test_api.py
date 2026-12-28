"""
Tests for src/api.py — exercises endpoints using FastAPI's TestClient.

The inference engine is mocked so no model weights or GPU are needed.
"""
import sys
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

try:
    import httpx
    from fastapi.testclient import TestClient
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

pytestmark = pytest.mark.skipif(
    not HAS_DEPS,
    reason="httpx or fastapi TestClient not available",
)

# ---------------------------------------------------------------------------
# Build a mock inference engine that returns immediately
# ---------------------------------------------------------------------------

def _make_mock_engine():
    from src.schemas import AnalysisResponse, Prediction, RiskLevel, ModelType, Modality
    mock = MagicMock()
    mock.predict.return_value = AnalysisResponse(
        status="success",
        prediction=Prediction.LEGITIMATE,
        probability=0.12,
        calibrated_probability=0.11,
        model_used=ModelType.EARLY_FUSION,
        modalities_used=[Modality.TEXT, Modality.METADATA],
        risk_level=RiskLevel.LOW,
        threshold_used=0.5,
        url="https://example.com",
        timestamp="2026-01-01T00:00:00Z",
    )
    return mock


@pytest.fixture(scope="module")
def client():
    import tempfile
    import src.api as api_module

    mock_engine = _make_mock_engine()

    with tempfile.TemporaryDirectory() as tmpdir:
        # Redirect file paths to temp dir
        orig_models  = api_module.MODELS_DIR
        orig_history = api_module.HISTORY_FILE
        orig_config  = api_module.CONFIG_FILE
        api_module.MODELS_DIR   = Path(tmpdir)
        api_module.HISTORY_FILE = Path(tmpdir) / "history.json"
        api_module.CONFIG_FILE  = Path(tmpdir) / "config.json"

        # Pre-inject the mock engine so _load_engine() returns it immediately
        api_module._engine = mock_engine

        with TestClient(api_module.app) as c:
            yield c

        api_module._engine      = None
        api_module.MODELS_DIR   = orig_models
        api_module.HISTORY_FILE = orig_history
        api_module.CONFIG_FILE  = orig_config


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health_returns_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Analyse — input validation
# ---------------------------------------------------------------------------

def test_analyse_missing_url_returns_422(client):
    r = client.post("/analyse", json={})
    assert r.status_code == 422


def test_analyse_empty_url_rejected(client):
    r = client.post("/analyse", json={"url": ""})
    assert r.status_code in (400, 422)


def test_analyse_valid_url_returns_200(client):
    r = client.post("/analyse", json={"url": "https://example.com"})
    assert r.status_code == 200


def test_analyse_response_has_required_fields(client):
    r = client.post("/analyse", json={"url": "https://example.com/login"})
    assert r.status_code == 200
    data = r.json()
    for field in ["status", "prediction", "risk_level", "modalities_used"]:
        assert field in data


def test_analyse_prediction_is_valid_enum(client):
    r = client.post("/analyse", json={"url": "https://example.com"})
    pred = r.json()["prediction"]
    assert pred in ("phishing", "legitimate", "insufficient_data", "analysis_error")


def test_analyse_with_html_accepted(client):
    r = client.post("/analyse", json={
        "url":  "https://example.com",
        "html": "<html><body><p>Test page</p></body></html>",
    })
    assert r.status_code == 200


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------

def test_history_returns_list(client):
    r = client.get("/history")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_history_limit_accepted(client):
    r = client.get("/history?limit=5&offset=0")
    assert r.status_code == 200
    assert len(r.json()) <= 5


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_get_config_shape(client):
    r = client.get("/config")
    assert r.status_code == 200
    for key in ["enabled", "alert_threshold", "monitored_domains", "excluded_domains"]:
        assert key in r.json()


def test_put_config_round_trips(client):
    payload = {
        "enabled": True,
        "capture_screenshots": False,
        "alert_threshold": 0.65,
        "monitored_domains": ["example.com"],
        "excluded_domains": ["trusted.com"],
        "preferred_model": "early_fusion",
        "max_history_entries": 300,
    }
    r = client.put("/config", json=payload)
    assert r.status_code == 200
    ret = r.json()
    assert ret["alert_threshold"] == pytest.approx(0.65)
    assert "example.com" in ret["monitored_domains"]
    assert ret["capture_screenshots"] is False


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def test_stats_has_required_keys(client):
    r = client.get("/stats")
    assert r.status_code == 200
    for key in ["total_analyses", "phishing_detected", "legitimate_detected",
                "risk_distribution", "model_usage"]:
        assert key in r.json()


def test_stats_counts_non_negative(client):
    data = client.get("/stats").json()
    assert data["total_analyses"] >= 0
    assert data["phishing_detected"] >= 0


# ---------------------------------------------------------------------------
# Clear history
# ---------------------------------------------------------------------------

def test_delete_history_empties_list(client):
    client.delete("/history")
    r = client.get("/history")
    assert r.json() == []


# ---------------------------------------------------------------------------
# Rate limiting — 5 requests should not trigger 429
# ---------------------------------------------------------------------------

def test_multiple_requests_no_rate_limit(client):
    for _ in range(5):
        r = client.post("/analyse", json={"url": "https://example.com"})
        assert r.status_code != 429

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

try:
    import httpx  # required by TestClient in newer FastAPI
    from fastapi.testclient import TestClient
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

pytestmark = pytest.mark.skipif(
    not HAS_DEPS,
    reason="httpx or fastapi TestClient not available",
)


@pytest.fixture(scope="module")
def client():
    """Create a TestClient with a temporary empty models directory."""
    import tempfile, os, importlib

    # Point the API to a temp dir so no real checkpoint loading occurs
    with tempfile.TemporaryDirectory() as tmpdir:
        # Patch paths before importing
        import src.api as api_module
        original_models_dir  = api_module.MODELS_DIR
        original_history     = api_module.HISTORY_FILE
        original_config      = api_module.CONFIG_FILE

        api_module.MODELS_DIR   = Path(tmpdir)
        api_module.HISTORY_FILE = Path(tmpdir) / "history.json"
        api_module.CONFIG_FILE  = Path(tmpdir) / "config.json"

        with TestClient(api_module.app) as c:
            yield c

        # Restore
        api_module.MODELS_DIR   = original_models_dir
        api_module.HISTORY_FILE = original_history
        api_module.CONFIG_FILE  = original_config


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

def test_health_returns_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "timestamp" in data


# ---------------------------------------------------------------------------
# Analyse endpoint — input validation
# ---------------------------------------------------------------------------

def test_analyse_missing_url_returns_422(client):
    r = client.post("/analyse", json={})
    assert r.status_code == 422


def test_analyse_empty_url_returns_422_or_400(client):
    r = client.post("/analyse", json={"url": ""})
    assert r.status_code in (400, 422)


def test_analyse_valid_url_returns_200(client):
    r = client.post("/analyse", json={"url": "https://example.com"})
    assert r.status_code == 200


def test_analyse_response_has_required_fields(client):
    r = client.post("/analyse", json={"url": "https://example.com/login"})
    assert r.status_code == 200
    data = r.json()
    for field in ["status", "prediction", "risk_level", "modalities_used"]:
        assert field in data, f"Missing field: {field}"


def test_analyse_prediction_is_valid_enum(client):
    r = client.post("/analyse", json={"url": "https://example.com"})
    assert r.status_code == 200
    pred = r.json()["prediction"]
    assert pred in ("phishing", "legitimate", "insufficient_data", "analysis_error")


def test_analyse_with_html_returns_200(client):
    r = client.post("/analyse", json={
        "url":  "https://example.com",
        "html": "<html><body><p>Test page content here</p></body></html>",
    })
    assert r.status_code == 200


# ---------------------------------------------------------------------------
# History endpoint
# ---------------------------------------------------------------------------

def test_history_returns_list(client):
    r = client.get("/history")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_history_limit_param_accepted(client):
    r = client.get("/history?limit=5&offset=0")
    assert r.status_code == 200


# ---------------------------------------------------------------------------
# Config endpoint
# ---------------------------------------------------------------------------

def test_get_config_returns_config(client):
    r = client.get("/config")
    assert r.status_code == 200
    data = r.json()
    for key in ["enabled", "alert_threshold", "monitored_domains", "excluded_domains"]:
        assert key in data, f"Missing key: {key}"


def test_put_config_round_trips(client):
    payload = {
        "enabled":             True,
        "capture_screenshots": False,
        "alert_threshold":     0.65,
        "monitored_domains":   ["example.com"],
        "excluded_domains":    ["trusted.com"],
        "preferred_model":     "early_fusion",
        "max_history_entries": 300,
    }
    r = client.put("/config", json=payload)
    assert r.status_code == 200
    returned = r.json()
    assert returned["alert_threshold"] == pytest.approx(0.65)
    assert "example.com" in returned["monitored_domains"]
    assert returned["capture_screenshots"] is False


# ---------------------------------------------------------------------------
# Stats endpoint
# ---------------------------------------------------------------------------

def test_stats_returns_expected_shape(client):
    r = client.get("/stats")
    assert r.status_code == 200
    data = r.json()
    for key in ["total_analyses", "phishing_detected", "legitimate_detected",
                "risk_distribution", "model_usage"]:
        assert key in data, f"Missing key: {key}"


def test_stats_counts_are_non_negative(client):
    r = client.get("/stats")
    data = r.json()
    assert data["total_analyses"] >= 0
    assert data["phishing_detected"] >= 0
    assert data["legitimate_detected"] >= 0


# ---------------------------------------------------------------------------
# Clear history
# ---------------------------------------------------------------------------

def test_delete_history_empties_it(client):
    r = client.delete("/history")
    assert r.status_code == 200
    assert "message" in r.json()

    r2 = client.get("/history")
    assert r2.json() == []


# ---------------------------------------------------------------------------
# Rate limiting (verify header present, not exhausted)
# ---------------------------------------------------------------------------

def test_multiple_requests_do_not_hit_rate_limit(client):
    for _ in range(5):
        r = client.post("/analyse", json={"url": "https://example.com"})
        assert r.status_code != 429, "Hit rate limit on only 5 requests"
