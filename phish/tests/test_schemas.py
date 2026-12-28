"""
Tests for src/schemas.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.schemas import (
    AnalysisRequest,
    AnalysisResponse,
    HistoryRecord,
    Modality,
    ModelType,
    MonitoringConfig,
    Prediction,
    RiskLevel,
)


# ---------------------------------------------------------------------------
# AnalysisRequest validation
# ---------------------------------------------------------------------------

def test_request_valid_url():
    req = AnalysisRequest(url="https://example.com")
    assert req.url == "https://example.com"


def test_request_strips_whitespace():
    req = AnalysisRequest(url="  https://example.com  ")
    assert req.url == "https://example.com"


def test_request_empty_url_raises():
    with pytest.raises(Exception):
        AnalysisRequest(url="")


def test_request_whitespace_only_url_raises():
    with pytest.raises(Exception):
        AnalysisRequest(url="   ")


# ---------------------------------------------------------------------------
# AnalysisResponse factories
# ---------------------------------------------------------------------------

def test_insufficient_response():
    r = AnalysisResponse.insufficient(url="https://example.com", reason="no image")
    assert r.prediction == Prediction.INSUFFICIENT_DATA
    assert r.status == "insufficient_data"
    assert "no image" in (r.error_message or "")


def test_error_response():
    r = AnalysisResponse.error(url="https://example.com", reason="timeout")
    assert r.prediction == Prediction.ANALYSIS_ERROR
    assert r.status == "error"


def test_success_response_probabilities_in_range():
    r = AnalysisResponse(
        status="success",
        prediction=Prediction.PHISHING,
        probability=0.92,
        calibrated_probability=0.88,
        model_used=ModelType.EARLY_FUSION,
        modalities_used=[Modality.TEXT, Modality.IMAGE, Modality.METADATA],
        risk_level=RiskLevel.HIGH,
        threshold_used=0.5,
    )
    assert 0.0 <= r.probability <= 1.0
    assert 0.0 <= r.calibrated_probability <= 1.0


def test_response_probability_out_of_range_raises():
    with pytest.raises(Exception):
        AnalysisResponse(
            status="success",
            prediction=Prediction.PHISHING,
            probability=1.5,  # > 1.0
            risk_level=RiskLevel.HIGH,
        )


# ---------------------------------------------------------------------------
# MonitoringConfig defaults
# ---------------------------------------------------------------------------

def test_monitoring_config_defaults():
    cfg = MonitoringConfig()
    assert cfg.enabled is True
    assert cfg.capture_screenshots is True
    assert 0.0 <= cfg.alert_threshold <= 1.0
    assert cfg.monitored_domains == []
    assert cfg.excluded_domains == []


def test_monitoring_config_threshold_range():
    with pytest.raises(Exception):
        MonitoringConfig(alert_threshold=1.5)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

def test_prediction_values():
    assert Prediction.PHISHING.value == "phishing"
    assert Prediction.LEGITIMATE.value == "legitimate"
    assert Prediction.INSUFFICIENT_DATA.value == "insufficient_data"
    assert Prediction.ANALYSIS_ERROR.value == "analysis_error"


def test_risk_level_values():
    assert RiskLevel.HIGH.value == "high"
    assert RiskLevel.MEDIUM.value == "medium"
    assert RiskLevel.LOW.value == "low"
    assert RiskLevel.UNKNOWN.value == "unknown"
