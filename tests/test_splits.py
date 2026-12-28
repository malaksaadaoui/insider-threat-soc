"""
Tests for src/data/splits.py.

Covers:
  - stratified_train_val_split: val_ratio within ±2%, hash disjointness
  - verify_hash_disjointness: overlap detection, clean pass
  - compute_class_weights: minority class gets higher weight

No actual dataset files are required; all tests use synthetic in-memory data.
"""

from __future__ import annotations

import os
import sys
from collections import Counter

import pytest
import torch

# Ensure src/ is on the import path.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.splits import (
    compute_class_weights,
    stratified_train_val_split,
    verify_hash_disjointness,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_samples(n_per_class: dict[int, int]) -> list[dict]:
    """Return a flat list of synthetic sample dicts.

    Parameters
    ----------
    n_per_class:
        Mapping of label → number of unique hashes for that class.
        Each hash gets exactly one sample dict.
    """
    samples: list[dict] = []
    counter = 0
    for label, count in n_per_class.items():
        for _ in range(count):
            samples.append({"hash": f"hash_{counter:06d}", "label": label})
            counter += 1
    return samples


# ---------------------------------------------------------------------------
# stratified_train_val_split
# ---------------------------------------------------------------------------


class TestStratifiedTrainValSplit:

    def test_val_ratio_approximately_correct(self):
        """Val split size is within ±2% of the requested ratio."""
        samples = _make_samples({0: 100, 1: 100, 2: 100, 3: 100, 4: 100})  # 500 total
        train, val = stratified_train_val_split(samples, val_ratio=0.2, seed=42)

        total = len(train) + len(val)
        actual_ratio = len(val) / total
        assert abs(actual_ratio - 0.2) <= 0.02, (
            f"Expected val_ratio ≈ 0.20 ± 0.02, got {actual_ratio:.4f}"
        )

    def test_val_ratio_custom(self):
        """Different val_ratios are honoured within ±2%."""
        samples = _make_samples({0: 200, 1: 200})
        for ratio in (0.1, 0.3):
            train, val = stratified_train_val_split(samples, val_ratio=ratio, seed=0)
            total = len(train) + len(val)
            actual = len(val) / total
            assert abs(actual - ratio) <= 0.02, (
                f"ratio={ratio}: expected ≈{ratio} ± 0.02, got {actual:.4f}"
            )

    def test_no_hash_in_both_splits(self):
        """No hash appears in both train and val."""
        samples = _make_samples({0: 150, 1: 150, 2: 50})
        train, val = stratified_train_val_split(samples, val_ratio=0.2, seed=7)

        train_hashes = {s["hash"] for s in train}
        val_hashes = {s["hash"] for s in val}
        overlap = train_hashes & val_hashes
        assert not overlap, f"Found {len(overlap)} hashes in both splits: {overlap}"

    def test_all_samples_accounted_for(self):
        """Every input sample ends up in exactly one of train or val."""
        samples = _make_samples({0: 60, 1: 60, 2: 30})
        train, val = stratified_train_val_split(samples, val_ratio=0.2, seed=1)
        assert len(train) + len(val) == len(samples)

    def test_stratification_preserves_class_balance(self):
        """Val split roughly preserves the class distribution."""
        samples = _make_samples({0: 100, 1: 100, 2: 100, 3: 100, 4: 100})
        _, val = stratified_train_val_split(samples, val_ratio=0.2, seed=42)

        val_label_counts = Counter(s["label"] for s in val)
        for label, count in val_label_counts.items():
            # Each class contributes ~20 samples to val; allow ±5
            assert abs(count - 20) <= 5, (
                f"Class {label}: expected ~20 val samples, got {count}"
            )

    def test_reproducibility(self):
        """Same seed produces the same split."""
        samples = _make_samples({0: 100, 1: 100})
        train_a, val_a = stratified_train_val_split(samples, seed=99)
        train_b, val_b = stratified_train_val_split(samples, seed=99)
        assert {s["hash"] for s in train_a} == {s["hash"] for s in train_b}
        assert {s["hash"] for s in val_a} == {s["hash"] for s in val_b}

    def test_different_seeds_produce_different_splits(self):
        """Different seeds produce (at least sometimes) different splits."""
        samples = _make_samples({0: 100, 1: 100})
        _, val_a = stratified_train_val_split(samples, seed=1)
        _, val_b = stratified_train_val_split(samples, seed=2)
        # With 200 samples the probability of identical splits by chance is ~0
        assert {s["hash"] for s in val_a} != {s["hash"] for s in val_b}

    def test_raises_on_empty_samples(self):
        with pytest.raises(ValueError, match="empty"):
            stratified_train_val_split([], val_ratio=0.2)

    def test_raises_on_invalid_val_ratio(self):
        samples = _make_samples({0: 10, 1: 10})
        with pytest.raises(ValueError, match="val_ratio"):
            stratified_train_val_split(samples, val_ratio=0.0)
        with pytest.raises(ValueError, match="val_ratio"):
            stratified_train_val_split(samples, val_ratio=1.0)

    def test_raises_on_missing_keys(self):
        bad_samples = [{"hash": "h1"}, {"hash": "h2"}]  # no 'label' key
        with pytest.raises((ValueError, KeyError)):
            stratified_train_val_split(bad_samples, val_ratio=0.2)

    def test_hash_grouped_correctly(self):
        """When a hash appears multiple times (multi-row), all its rows stay together."""
        # Build 50 unique hashes, each appearing twice (100 rows total)
        samples: list[dict] = []
        for i in range(50):
            h = f"multi_{i:04d}"
            lbl = i % 5
            samples.append({"hash": h, "label": lbl})
            samples.append({"hash": h, "label": lbl})  # duplicate row

        train, val = stratified_train_val_split(samples, val_ratio=0.2, seed=42)
        train_hashes = {s["hash"] for s in train}
        val_hashes = {s["hash"] for s in val}
        overlap = train_hashes & val_hashes
        assert not overlap, (
            f"Multi-row hash found in both splits: {overlap}"
        )


# ---------------------------------------------------------------------------
# verify_hash_disjointness
# ---------------------------------------------------------------------------


class TestVerifyHashDisjointness:

    def test_disjoint_sets_return_true(self):
        """Clean splits → disjoint=True with empty overlaps."""
        train = {"h1", "h2", "h3"}
        adv = {"h4", "h5"}
        obfus = {"h6", "h7"}

        result = verify_hash_disjointness(train, ("adv", adv), ("obfus", obfus))
        assert result["disjoint"] is True
        assert result["overlaps"] == {}
        assert isinstance(result["message"], str)
        assert len(result["message"]) > 0

    def test_overlap_in_one_split_returns_false(self):
        """Overlap between train and adv → disjoint=False."""
        train = {"h1", "h2", "h3"}
        adv = {"h2", "h4"}      # h2 is in both train and adv
        obfus = {"h5", "h6"}

        result = verify_hash_disjointness(train, ("adv", adv), ("obfus", obfus))
        assert result["disjoint"] is False
        assert "adv" in result["overlaps"]
        assert result["overlaps"]["adv"] == {"h2"}
        assert "obfus" not in result["overlaps"]

    def test_overlap_in_multiple_splits_returns_false(self):
        """Overlaps in both adv and obfus → disjoint=False, both reported."""
        train = {"h1", "h2", "h3"}
        adv = {"h2", "h4"}
        obfus = {"h3", "h5"}

        result = verify_hash_disjointness(train, ("adv", adv), ("obfus", obfus))
        assert result["disjoint"] is False
        assert "adv" in result["overlaps"]
        assert "obfus" in result["overlaps"]
        assert result["overlaps"]["adv"] == {"h2"}
        assert result["overlaps"]["obfus"] == {"h3"}

    def test_overlap_message_contains_invalid_warning(self):
        """Failure message must clearly state robustness evaluation is INVALID."""
        train = {"a", "b"}
        adv = {"b", "c"}

        result = verify_hash_disjointness(train, ("adv", adv))
        assert "INVALID" in result["message"]

    def test_overlap_message_names_split(self):
        """Failure message names the overlapping split."""
        train = {"x", "y"}
        custom = {"y", "z"}

        result = verify_hash_disjointness(train, ("custom_split", custom))
        assert "custom_split" in result["message"]

    def test_no_other_splits(self):
        """With zero other splits there is nothing to overlap → disjoint=True."""
        result = verify_hash_disjointness({"a", "b"})
        assert result["disjoint"] is True
        assert result["overlaps"] == {}

    def test_empty_train_is_disjoint(self):
        """An empty train set trivially overlaps with nothing."""
        result = verify_hash_disjointness(set(), ("adv", {"h1", "h2"}))
        assert result["disjoint"] is True

    def test_exact_overlap_set_reported(self):
        """The returned overlap set exactly matches the intersection."""
        train = {"a", "b", "c", "d"}
        adv = {"b", "d", "e"}

        result = verify_hash_disjointness(train, ("adv", adv))
        assert result["overlaps"]["adv"] == {"b", "d"}

    def test_disjoint_pass_message_mentions_pass(self):
        """Pass message should indicate the check passed."""
        train = {"x"}
        result = verify_hash_disjointness(train, ("adv", {"y"}))
        assert "PASS" in result["message"]


# ---------------------------------------------------------------------------
# compute_class_weights
# ---------------------------------------------------------------------------


class TestComputeClassWeights:

    def test_minority_class_gets_higher_weight(self):
        """A class with fewer samples gets a larger weight."""
        # Class 0: 10 samples (minority), Class 1: 90 samples (majority)
        samples = (
            [{"label": 0}] * 10 +
            [{"label": 1}] * 90
        )
        weights = compute_class_weights(samples, num_classes=2)
        assert weights[0] > weights[1], (
            f"Minority class 0 (10 samples) should have weight > "
            f"majority class 1 (90 samples), got {weights.tolist()}"
        )

    def test_weights_sum_to_num_classes(self):
        """Weights must sum to num_classes (normalized)."""
        samples = (
            [{"label": 0}] * 100 +
            [{"label": 1}] * 50 +
            [{"label": 2}] * 25 +
            [{"label": 3}] * 200 +
            [{"label": 4}] * 125
        )
        num_classes = 5
        weights = compute_class_weights(samples, num_classes=num_classes)
        assert abs(weights.sum().item() - num_classes) < 1e-4, (
            f"Expected weights to sum to {num_classes}, got {weights.sum().item():.6f}"
        )

    def test_equal_counts_give_equal_weights(self):
        """Balanced classes produce uniform weights."""
        samples = (
            [{"label": 0}] * 50 +
            [{"label": 1}] * 50 +
            [{"label": 2}] * 50
        )
        weights = compute_class_weights(samples, num_classes=3)
        assert torch.allclose(weights, weights[0].expand(3), atol=1e-5), (
            f"Balanced classes should have equal weights, got {weights.tolist()}"
        )

    def test_output_shape(self):
        """Returns a tensor of shape [num_classes]."""
        samples = [{"label": i % 5} for i in range(50)]
        weights = compute_class_weights(samples, num_classes=5)
        assert weights.shape == torch.Size([5])
        assert weights.dtype == torch.float32

    def test_all_weights_positive(self):
        """All class weights must be strictly positive."""
        samples = [{"label": i % 3} for i in range(30)]
        weights = compute_class_weights(samples, num_classes=3)
        assert (weights > 0).all(), f"All weights must be positive, got {weights.tolist()}"

    def test_inverse_frequency_ratio(self):
        """weight[minority] / weight[majority] ≈ count[majority] / count[minority]."""
        # Class 0: 20 samples, Class 1: 80 samples
        samples = [{"label": 0}] * 20 + [{"label": 1}] * 80
        weights = compute_class_weights(samples, num_classes=2)
        expected_ratio = 80.0 / 20.0  # = 4.0
        actual_ratio = (weights[0] / weights[1]).item()
        assert abs(actual_ratio - expected_ratio) < 1e-4, (
            f"Expected weight ratio {expected_ratio}, got {actual_ratio:.6f}"
        )

    def test_raises_on_empty_samples(self):
        with pytest.raises(ValueError, match="empty"):
            compute_class_weights([], num_classes=5)

    def test_raises_on_out_of_range_label(self):
        samples = [{"label": 0}, {"label": 5}]  # label 5 out of range for num_classes=5
        with pytest.raises(ValueError, match="out of range"):
            compute_class_weights(samples, num_classes=5)

    def test_unseen_class_does_not_crash(self):
        """A class with zero samples in the data should not cause division-by-zero."""
        # Only classes 0 and 1 appear; class 2 is absent.
        samples = [{"label": 0}] * 30 + [{"label": 1}] * 70
        weights = compute_class_weights(samples, num_classes=3)
        assert weights.shape == torch.Size([3])
        assert (weights > 0).all()
        assert torch.isfinite(weights).all()
