"""
Hypothesis property-based tests for `verify_hash_disjointness`.

**Validates: Requirements 7.1, 7.2, 7.3**

Properties tested
-----------------
P1 — Overlap detection:
    For any two sets where train ∩ adv is non-empty,
    ``verify_hash_disjointness`` returns ``disjoint=False``.

P2 — Clean pass:
    For any two disjoint sets, ``verify_hash_disjointness`` returns
    ``disjoint=True`` and ``overlaps`` is empty.

P3 — Overlap set correctness:
    The returned ``overlaps["adv"]`` equals exactly ``train ∩ adv``.

P4 — Empty sets are always disjoint:
    ``verify_hash_disjointness(set(), [("adv", set())])`` returns
    ``disjoint=True``.
"""

from __future__ import annotations

import os
import sys

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

# Ensure src/ is on the import path.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.splits import verify_hash_disjointness

# ---------------------------------------------------------------------------
# Shared strategy
# ---------------------------------------------------------------------------

_hash_set = st.sets(st.text(min_size=1, max_size=20), max_size=50)


# ---------------------------------------------------------------------------
# P1 — Overlap detection
# ---------------------------------------------------------------------------


@given(
    train=_hash_set,
    extra=_hash_set,
    shared=st.sets(st.text(min_size=1, max_size=20), min_size=1, max_size=10),
)
@settings(max_examples=200)
def test_p1_overlap_detection(train, extra, shared):
    """**Validates: Requirements 7.1**

    When ``train`` and ``adv`` share at least one hash,
    ``verify_hash_disjointness`` must report ``disjoint=False``.
    """
    # Guarantee a non-empty intersection by injecting `shared` into both sets.
    train_set = train | shared
    adv_set = extra | shared

    result = verify_hash_disjointness(train_set, ("adv", adv_set))

    assert result["disjoint"] is False, (
        f"Expected disjoint=False for overlapping sets "
        f"(shared={shared!r}), got disjoint=True"
    )


# ---------------------------------------------------------------------------
# P2 — Clean pass
# ---------------------------------------------------------------------------


@given(
    train=_hash_set,
    adv=_hash_set,
)
@settings(max_examples=200)
def test_p2_clean_pass(train, adv):
    """**Validates: Requirements 7.2**

    When ``train`` and ``adv`` are disjoint,
    ``verify_hash_disjointness`` must return ``disjoint=True``
    and ``overlaps`` must be empty.
    """
    # Remove any accidental intersection so the two sets are truly disjoint.
    adv_disjoint = adv - train

    result = verify_hash_disjointness(train, ("adv", adv_disjoint))

    assert result["disjoint"] is True, (
        f"Expected disjoint=True for disjoint sets "
        f"(train={train!r}, adv={adv_disjoint!r}), got disjoint=False"
    )
    assert result["overlaps"] == {}, (
        f"Expected empty overlaps dict, got {result['overlaps']!r}"
    )


# ---------------------------------------------------------------------------
# P3 — Overlap set correctness
# ---------------------------------------------------------------------------


@given(
    train=_hash_set,
    adv=_hash_set,
)
@settings(max_examples=200)
def test_p3_overlap_set_correctness(train, adv):
    """**Validates: Requirements 7.3**

    The returned ``overlaps["adv"]`` must equal exactly ``train ∩ adv``.
    When the intersection is empty the key must be absent from ``overlaps``.
    """
    result = verify_hash_disjointness(train, ("adv", adv))
    expected_overlap = train & adv

    if expected_overlap:
        assert "adv" in result["overlaps"], (
            f"Expected 'adv' key in overlaps for non-empty intersection "
            f"{expected_overlap!r}"
        )
        assert result["overlaps"]["adv"] == expected_overlap, (
            f"overlaps['adv']={result['overlaps']['adv']!r} != "
            f"expected intersection {expected_overlap!r}"
        )
    else:
        assert "adv" not in result["overlaps"], (
            f"Expected no 'adv' key for empty intersection, "
            f"got overlaps={result['overlaps']!r}"
        )


# ---------------------------------------------------------------------------
# P4 — Empty sets are always disjoint
# ---------------------------------------------------------------------------


def test_p4_empty_sets_always_disjoint():
    """**Validates: Requirements 7.2**

    ``verify_hash_disjointness(set(), [("adv", set())])`` must return
    ``disjoint=True`` because the empty set is disjoint from everything.
    """
    result = verify_hash_disjointness(set(), ("adv", set()))

    assert result["disjoint"] is True, (
        f"Expected disjoint=True for two empty sets, got {result!r}"
    )
    assert result["overlaps"] == {}, (
        f"Expected empty overlaps for two empty sets, got {result['overlaps']!r}"
    )
