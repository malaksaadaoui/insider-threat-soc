"""
Hypothesis property-based tests for model branches and heads.

Tasks covered
-------------
3.2 — StaticBranch: output shape, finiteness, zero masking, partial masking
3.4 — ClassifierHead5: output shape, finiteness, not-all-equal across batch

**Validates: Requirements 2.1, 3.3**
"""

from __future__ import annotations

import os
import sys

import torch
from hypothesis import given, settings, assume
from hypothesis import strategies as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.models.static_branch import StaticBranch
from src.models.heads import ClassifierHead5


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_cfg() -> Config:
    return Config()


def _finite_floats() -> st.SearchStrategy:
    """Float strategy that avoids NaN/Inf which are invalid NN inputs."""
    return st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)


# ---------------------------------------------------------------------------
# Task 3.2 — StaticBranch property tests
# **Validates: Requirements 2.1**
# ---------------------------------------------------------------------------


@given(batch_size=st.integers(min_value=1, max_value=32))
@settings(max_examples=50)
def test_p4_static_branch_output_shape(batch_size: int) -> None:
    """**Validates: Requirements 2.1**

    P — Output shape: for any batch size in [1, 32],
    StaticBranch output shape must be (batch, 128).
    """
    cfg = _make_cfg()
    model = StaticBranch(cfg).eval()
    x = torch.randn(batch_size, 79)
    available = torch.ones(batch_size, dtype=torch.bool)

    with torch.no_grad():
        out = model(x, available)

    assert out.shape == (batch_size, 128), (
        f"Expected shape ({batch_size}, 128), got {out.shape}"
    )


@given(batch_size=st.integers(min_value=1, max_value=32))
@settings(max_examples=50)
def test_p4_static_branch_finiteness(batch_size: int) -> None:
    """**Validates: Requirements 2.1**

    P — Finiteness: for any finite float input x,
    StaticBranch output contains no NaN or Inf values.
    """
    cfg = _make_cfg()
    model = StaticBranch(cfg).eval()
    x = torch.randn(batch_size, 79)
    available = torch.ones(batch_size, dtype=torch.bool)

    with torch.no_grad():
        out = model(x, available)

    assert torch.isfinite(out).all(), (
        "StaticBranch produced non-finite values (NaN or Inf) for finite input"
    )


@given(batch_size=st.integers(min_value=1, max_value=32))
@settings(max_examples=50)
def test_p4_static_branch_zero_masking(batch_size: int) -> None:
    """**Validates: Requirements 2.1**

    P — Zero masking: when available is all-False for every sample,
    the entire output tensor must be all zeros.
    """
    cfg = _make_cfg()
    model = StaticBranch(cfg).eval()
    x = torch.randn(batch_size, 79)
    available = torch.zeros(batch_size, dtype=torch.bool)  # all unavailable

    with torch.no_grad():
        out = model(x, available)

    assert out.shape == (batch_size, 128), (
        f"Shape mismatch: expected ({batch_size}, 128), got {out.shape}"
    )
    assert torch.all(out == 0.0), (
        "Expected all-zero output when every sample is marked unavailable"
    )


@given(
    batch_size=st.integers(min_value=2, max_value=32),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=50)
def test_p4_static_branch_partial_masking(batch_size: int, seed: int) -> None:
    """**Validates: Requirements 2.1**

    P — Partial masking: in a mixed-availability batch,
    - unavailable rows are exactly zero,
    - available rows are not all-zero (the model responds to input).
    Uses eval mode to disable dropout.
    """
    torch.manual_seed(seed)
    cfg = _make_cfg()
    model = StaticBranch(cfg).eval()

    # Build a boolean mask with at least one True and at least one False.
    # We guarantee this by forcing index 0 → True and index 1 → False,
    # then sampling the rest randomly.
    mask_list = [True, False]
    for _ in range(batch_size - 2):
        mask_list.append(bool(torch.randint(0, 2, (1,)).item()))

    available = torch.tensor(mask_list, dtype=torch.bool)
    x = torch.randn(batch_size, 79)

    with torch.no_grad():
        out = model(x, available)

    # Unavailable rows must be zero
    unavail_rows = out[~available]
    assert torch.all(unavail_rows == 0.0), (
        "Unavailable rows should be zeroed out in the output"
    )

    # Available rows should not be all-zero (the model is computing embeddings)
    avail_rows = out[available]
    assert not torch.all(avail_rows == 0.0), (
        "Available rows should not all be zero — model must respond to input"
    )


# ---------------------------------------------------------------------------
# Task 3.4 — ClassifierHead5 property tests
# **Validates: Requirements 3.3**
# ---------------------------------------------------------------------------


@given(
    batch_size=st.integers(min_value=1, max_value=32),
    input_dim=st.sampled_from([128, 256, 384]),
)
@settings(max_examples=50)
def test_p6_classifier_head5_output_shape(batch_size: int, input_dim: int) -> None:
    """**Validates: Requirements 3.3**

    P — Output shape: for any batch size in [1, 32] and input_dim in
    {128, 256, 384}, ClassifierHead5 output shape must be (batch, 5).
    """
    cfg = _make_cfg()
    head = ClassifierHead5(input_dim, cfg).eval()
    x = torch.randn(batch_size, input_dim)

    with torch.no_grad():
        out = head(x)

    assert out.shape == (batch_size, 5), (
        f"Expected shape ({batch_size}, 5), got {out.shape}"
    )


@given(
    batch_size=st.integers(min_value=1, max_value=32),
    input_dim=st.sampled_from([128, 256, 384]),
)
@settings(max_examples=50)
def test_p6_classifier_head5_finiteness(batch_size: int, input_dim: int) -> None:
    """**Validates: Requirements 3.3**

    P — Finiteness: for any finite float input,
    ClassifierHead5 output contains no NaN or Inf values.
    """
    cfg = _make_cfg()
    head = ClassifierHead5(input_dim, cfg).eval()
    x = torch.randn(batch_size, input_dim)

    with torch.no_grad():
        out = head(x)

    assert torch.isfinite(out).all(), (
        "ClassifierHead5 produced non-finite values (NaN or Inf) for finite input"
    )


@given(
    batch_size=st.integers(min_value=2, max_value=32),
    input_dim=st.sampled_from([128, 256, 384]),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=50)
def test_p6_classifier_head5_not_all_equal(
    batch_size: int, input_dim: int, seed: int
) -> None:
    """**Validates: Requirements 3.3**

    P — Not all equal: given distinct random inputs the model must
    produce at least two different output rows, confirming it responds
    to input variation rather than collapsing to a constant function.
    """
    torch.manual_seed(seed)
    cfg = _make_cfg()
    head = ClassifierHead5(input_dim, cfg).eval()

    # Construct inputs that differ from each other — randn will almost
    # surely produce distinct rows for any batch_size >= 2.
    x = torch.randn(batch_size, input_dim)

    with torch.no_grad():
        out = head(x)

    # Check that not every row in the output is identical.
    first_row = out[0].unsqueeze(0)                        # [1, 5]
    all_same = torch.all(torch.isclose(out, first_row.expand_as(out)))
    assert not all_same, (
        "ClassifierHead5 collapsed to a constant output across all batch rows; "
        "it must respond to input variation"
    )
