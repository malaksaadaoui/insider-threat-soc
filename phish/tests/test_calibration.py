"""
Tests for src/calibration.py
"""
import sys
from pathlib import Path
import tempfile

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from src.calibration import (
    TemperatureCalibrator,
    find_optimal_threshold,
    reliability_diagram_data,
)


# ---------------------------------------------------------------------------
# TemperatureCalibrator
# ---------------------------------------------------------------------------

class TestTemperatureCalibrator:
    def test_identity_at_temperature_1(self):
        cal = TemperatureCalibrator(temperature=1.0)
        assert cal.calibrate(0.8) == pytest.approx(0.8, abs=1e-5)

    def test_low_temperature_increases_confidence(self):
        cal = TemperatureCalibrator(temperature=0.5)
        p_in  = 0.7
        p_out = cal.calibrate(p_in)
        assert p_out > p_in  # sharper → higher prob for high-prob input

    def test_high_temperature_reduces_confidence(self):
        cal = TemperatureCalibrator(temperature=2.0)
        p_in  = 0.8
        p_out = cal.calibrate(p_in)
        assert p_out < p_in  # softer → lower prob for high-prob input

    def test_output_in_valid_range(self):
        cal = TemperatureCalibrator(temperature=1.5)
        for p in [0.0, 0.1, 0.5, 0.9, 1.0]:
            out = cal.calibrate(p)
            assert 0.0 <= out <= 1.0, f"Output {out} out of range for input {p}"

    def test_temperature_clamped_above_minimum(self):
        cal = TemperatureCalibrator(temperature=-1.0)
        assert cal.temperature >= 0.1

    def test_save_and_load(self):
        import tempfile, os
        cal  = TemperatureCalibrator(temperature=1.73)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cal.json"
            cal.save(path)
            cal2 = TemperatureCalibrator.load(path)
        assert cal2.temperature == pytest.approx(1.73, abs=1e-6)
        # Calibrated output should be identical
        assert cal.calibrate(0.65) == pytest.approx(cal2.calibrate(0.65), abs=1e-6)


# ---------------------------------------------------------------------------
# Threshold optimisation
# ---------------------------------------------------------------------------

class TestFindOptimalThreshold:
    def _make_data(self, n=200, seed=42):
        rng = np.random.default_rng(seed)
        labels = rng.integers(0, 2, size=n)
        # Correlated probabilities
        probs = np.where(labels == 1,
                         rng.beta(5, 2, size=n),
                         rng.beta(2, 5, size=n))
        return labels, probs

    def test_returns_tuple(self):
        labels, probs = self._make_data()
        result = find_optimal_threshold(labels, probs)
        assert len(result) == 2

    def test_threshold_in_valid_range(self):
        labels, probs = self._make_data()
        thresh, score = find_optimal_threshold(labels, probs)
        assert 0.0 < thresh < 1.0

    def test_metric_score_between_0_and_1(self):
        labels, probs = self._make_data()
        thresh, score = find_optimal_threshold(labels, probs)
        assert 0.0 <= score <= 1.0

    def test_recall_metric_accepted(self):
        labels, probs = self._make_data()
        thresh, score = find_optimal_threshold(labels, probs, metric="recall")
        assert 0.0 < thresh < 1.0

    def test_unknown_metric_raises(self):
        labels, probs = self._make_data()
        with pytest.raises(ValueError):
            find_optimal_threshold(labels, probs, metric="nonexistent")


# ---------------------------------------------------------------------------
# Reliability diagram
# ---------------------------------------------------------------------------

class TestReliabilityDiagramData:
    def _make_calibrated_data(self, n=500, seed=0):
        rng    = np.random.default_rng(seed)
        probs  = rng.uniform(0, 1, size=n)
        labels = (rng.uniform(0, 1, size=n) < probs).astype(int)
        return labels, probs

    def test_output_keys_present(self):
        labels, probs = self._make_calibrated_data()
        result = reliability_diagram_data(labels, probs)
        for key in ["bin_centers", "mean_predicted", "frac_positives", "counts", "ece", "brier_score"]:
            assert key in result, f"Missing key: {key}"

    def test_bin_count_matches_n_bins(self):
        labels, probs = self._make_calibrated_data()
        result = reliability_diagram_data(labels, probs, n_bins=10)
        assert len(result["bin_centers"]) == 10

    def test_ece_non_negative(self):
        labels, probs = self._make_calibrated_data()
        result = reliability_diagram_data(labels, probs)
        assert result["ece"] >= 0.0

    def test_brier_score_non_negative(self):
        labels, probs = self._make_calibrated_data()
        result = reliability_diagram_data(labels, probs)
        assert result["brier_score"] >= 0.0

    def test_perfectly_calibrated_low_ece(self):
        # Perfect calibration: p(y=1) = prob
        rng    = np.random.default_rng(1)
        probs  = np.linspace(0.05, 0.95, 1000)
        labels = (rng.uniform(0, 1, 1000) < probs).astype(int)
        result = reliability_diagram_data(labels, probs)
        assert result["ece"] < 0.1  # Should be close to 0
