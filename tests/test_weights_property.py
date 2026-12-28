"""
Property-based tests for `compute_class_weights` in src/data/splits.py.

Properties verified:
  P5 — Weights sum to num_classes (within 1e-4).
  P6 — All weights are strictly positive.
  P7 — Minority class receives a higher weight than a majority class.
  P8 — When all classes have equal sample counts, all weights are equal.

**Validates: Requirements 6.1, 6.2**
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

# Ensure src/ is on the import path.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.splits import compute_class_weights

# ---------------------------------------------------------------------------
# Shared strategies
# ---------------------------------------------------------------------------

# num_classes in [2, 10]
num_classes_st = st.integers(min_value=2, max_value=10)


def samples_for_classes(num_classes: int, min_per_class: int = 1):
    """Strategy: produce a flat list of sample dicts covering all classes.

    Each class gets at least `min_per_class` samples; additional samples are
    drawn randomly so that edge cases (very unbalanced datasets) are explored.
    """
    # Build a list-of-counts strategy: one count per class, each in [min, 50].
    counts_st = st.lists(
        st.integers(min_value=min_per_class, max_value=50),
        min_size=num_classes,
        max_size=num_classes,
    )

    @st.composite
    def _build(draw):
        counts = draw(counts_st)
        samples: list[dict] = []
        for label, count in enumerate(counts):
            samples.extend({"label": label} for _ in range(count))
        return samples

    return _build()


# ---------------------------------------------------------------------------
# P5 — Weights sum to num_classes
# ---------------------------------------------------------------------------

@given(num_classes_st.flatmap(lambda n: st.tuples(st.just(n), samples_for_classes(n))))
@settings(max_examples=200)
def test_p5_weights_sum_to_num_classes(args):
    """**Validates: Requirements 6.1, 6.2**

    P5: sum(compute_class_weights(samples, num_classes)) ≈ num_classes (tol 1e-4).
    """
    num_classes, samples = args
    weights = compute_class_weights(samples, num_classes=num_classes)
    total = weights.sum().item()
    assert abs(total - num_classes) < 1e-4, (
        f"Expected weights to sum to {num_classes}, got {total:.6f} "
        f"(diff {abs(total - num_classes):.2e})"
    )


# ---------------------------------------------------------------------------
# P6 — All weights strictly positive
# ---------------------------------------------------------------------------

@given(num_classes_st.flatmap(lambda n: st.tuples(st.just(n), samples_for_classes(n))))
@settings(max_examples=200)
def test_p6_all_weights_positive(args):
    """**Validates: Requirements 6.1, 6.2**

    P6: Every weight in the returned tensor is > 0.
    """
    num_classes, samples = args
    weights = compute_class_weights(samples, num_classes=num_classes)
    assert (weights > 0).all(), (
        f"Expected all weights > 0, got {weights.tolist()}"
    )


# ---------------------------------------------------------------------------
# P7 — Minority class gets higher weight than majority class
# ---------------------------------------------------------------------------

@given(
    num_classes_st.flatmap(
        lambda n: st.tuples(
            st.just(n),
            # Pick two distinct class indices: minority_cls < majority_cls.
            st.integers(min_value=0, max_value=n - 1).flatmap(
                lambda a: st.integers(min_value=0, max_value=n - 1)
                .filter(lambda b: b != a)
                .map(lambda b: (a, b))
            ),
            # Minority count strictly less than majority count.
            st.integers(min_value=1, max_value=20).flatmap(
                lambda minority_count: st.integers(
                    min_value=minority_count + 1, max_value=50
                ).map(lambda majority_count: (minority_count, majority_count))
            ),
        )
    )
)
@settings(max_examples=300)
def test_p7_minority_gets_higher_weight(args):
    """**Validates: Requirements 6.1, 6.2**

    P7: If class A has fewer samples than class B, weight[A] > weight[B].
    """
    num_classes, (cls_a, cls_b), (count_a, count_b) = args
    # count_a < count_b (cls_a is the minority, cls_b is the majority)
    # Build samples: every class gets at least 1 sample; override cls_a and cls_b.
    samples: list[dict] = []
    for c in range(num_classes):
        if c == cls_a:
            count = count_a
        elif c == cls_b:
            count = count_b
        else:
            count = 1  # neutral filler
        samples.extend({"label": c} for _ in range(count))

    weights = compute_class_weights(samples, num_classes=num_classes)
    assert weights[cls_a].item() > weights[cls_b].item(), (
        f"Class {cls_a} has {count_a} samples (minority) but weight "
        f"{weights[cls_a].item():.6f} ≤ class {cls_b} weight "
        f"{weights[cls_b].item():.6f} ({count_b} samples)"
    )


# ---------------------------------------------------------------------------
# P8 — Equal counts produce equal weights
# ---------------------------------------------------------------------------

@given(
    num_classes_st,
    st.integers(min_value=1, max_value=100),
)
@settings(max_examples=200)
def test_p8_equal_counts_equal_weights(num_classes, count_per_class):
    """**Validates: Requirements 6.1, 6.2**

    P8: When every class has exactly `count_per_class` samples, all weights
    must be equal (within floating-point tolerance 1e-5).
    """
    samples: list[dict] = []
    for label in range(num_classes):
        samples.extend({"label": label} for _ in range(count_per_class))

    weights = compute_class_weights(samples, num_classes=num_classes)

    expected_weight = weights[0].item()
    for i in range(1, num_classes):
        assert abs(weights[i].item() - expected_weight) < 1e-5, (
            f"Expected all weights equal ({expected_weight:.6f}), "
            f"but weight[{i}] = {weights[i].item():.6f}"
        )
