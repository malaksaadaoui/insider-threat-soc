"""
Phish360 — Probability calibration utilities.

Implements temperature scaling and reliability diagram generation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Temperature scaling (numpy-only, for inference without training deps)
# ---------------------------------------------------------------------------

class TemperatureCalibrator:
    """
    Thin wrapper around a single temperature value.

    Use TemperatureScaler (in src/models.py) during training to fit the
    temperature on validation logits, then export it here for inference.
    """

    def __init__(self, temperature: float = 1.0):
        self.temperature = max(temperature, 0.1)

    def calibrate(self, raw_prob_phishing: float) -> float:
        """
        Apply temperature scaling to a raw softmax probability.

        raw_prob_phishing: probability in [0, 1] for the phishing class.
        Returns: calibrated probability.
        """
        if self.temperature == 1.0:
            return raw_prob_phishing
        # Inverse-softmax → logit → scale → softmax
        p = np.clip(raw_prob_phishing, 1e-7, 1 - 1e-7)
        logit = np.log(p / (1.0 - p))
        scaled_logit = logit / self.temperature
        return float(1.0 / (1.0 + np.exp(-scaled_logit)))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"temperature": self.temperature}, f)

    @classmethod
    def load(cls, path: Path) -> "TemperatureCalibrator":
        with open(path) as f:
            data = json.load(f)
        return cls(temperature=data["temperature"])


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------

def find_optimal_threshold(
    labels:    np.ndarray,
    probs:     np.ndarray,
    metric:    str = "f1",
    n_steps:   int = 100,
) -> Tuple[float, float]:
    """
    Sweep classification thresholds on (labels, probs) and return the
    threshold that maximises the chosen metric.

    Parameters
    ----------
    labels  : binary ground-truth array
    probs   : predicted phishing probability array
    metric  : "f1" | "recall" | "precision" | "balanced"
    n_steps : number of threshold candidates between 0.01 and 0.99

    Returns
    -------
    (optimal_threshold, metric_value_at_threshold)
    """
    from sklearn.metrics import f1_score, precision_recall_curve

    thresholds = np.linspace(0.01, 0.99, n_steps)
    best_thresh = 0.5
    best_score  = -1.0

    for t in thresholds:
        preds = (probs >= t).astype(int)
        if metric == "f1":
            score = f1_score(labels, preds, zero_division=0)
        elif metric == "recall":
            from sklearn.metrics import recall_score
            score = recall_score(labels, preds, zero_division=0)
        elif metric == "precision":
            from sklearn.metrics import precision_score
            score = precision_score(labels, preds, zero_division=0)
        elif metric == "balanced":
            from sklearn.metrics import balanced_accuracy_score
            score = balanced_accuracy_score(labels, preds)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if score > best_score:
            best_score  = score
            best_thresh = float(t)

    return best_thresh, best_score


# ---------------------------------------------------------------------------
# Reliability diagram
# ---------------------------------------------------------------------------

def reliability_diagram_data(
    labels: np.ndarray,
    probs:  np.ndarray,
    n_bins: int = 10,
) -> Dict:
    """
    Compute data for a reliability diagram (calibration curve).

    Returns a dict with:
        bin_centers, mean_predicted, fraction_positives, counts, ece
    """
    bins           = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers    = (bins[:-1] + bins[1:]) / 2
    mean_predicted = []
    frac_positives = []
    counts         = []

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            mean_predicted.append(float((lo + hi) / 2))
            frac_positives.append(0.0)
        else:
            mean_predicted.append(float(probs[mask].mean()))
            frac_positives.append(float(labels[mask].mean()))
        counts.append(int(mask.sum()))

    # Expected Calibration Error
    ece = sum(
        abs(mp - fp) * c / max(len(labels), 1)
        for mp, fp, c in zip(mean_predicted, frac_positives, counts)
    )

    # Brier score
    brier = float(np.mean((probs - labels.astype(float)) ** 2))

    return {
        "bin_centers":     bin_centers.tolist(),
        "mean_predicted":  mean_predicted,
        "frac_positives":  frac_positives,
        "counts":          counts,
        "ece":             ece,
        "brier_score":     brier,
    }
