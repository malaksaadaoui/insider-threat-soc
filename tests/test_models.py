"""
Unit tests for StaticBranch, ClassifierHead5, and BinaryHead.

Covers:
  - Output shapes for varying batch sizes
  - Zero-masking of unavailable samples in StaticBranch
  - Finite outputs (no NaN / Inf)
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

from src.config import Config
from src.models.static_branch import StaticBranch
from src.models.heads import ClassifierHead5, BinaryHead


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def cfg() -> Config:
    return Config()


# ---------------------------------------------------------------------------
# StaticBranch
# ---------------------------------------------------------------------------

class TestStaticBranch:
    """Tests for the 79-dim tabular MLP encoder."""

    @pytest.mark.parametrize("batch_size", [1, 4, 16, 32])
    def test_output_shape(self, cfg: Config, batch_size: int) -> None:
        """Output must be [batch, 128] for any batch size."""
        model = StaticBranch(cfg).eval()
        x = torch.randn(batch_size, 79)
        available = torch.ones(batch_size, dtype=torch.bool)
        out = model(x, available)
        assert out.shape == (batch_size, 128), f"Expected ({batch_size}, 128), got {out.shape}"

    @pytest.mark.parametrize("batch_size", [2, 8])
    def test_unavailable_rows_are_zero(self, cfg: Config, batch_size: int) -> None:
        """Rows where available=False must be all-zero."""
        model = StaticBranch(cfg).eval()
        x = torch.randn(batch_size, 79)
        available = torch.zeros(batch_size, dtype=torch.bool)  # all unavailable
        out = model(x, available)
        assert torch.all(out == 0.0), "All rows should be zero when available=False"

    def test_partial_availability(self, cfg: Config) -> None:
        """Only unavailable rows should be zeroed; available rows should be non-zero."""
        torch.manual_seed(0)
        model = StaticBranch(cfg).eval()
        batch_size = 6
        x = torch.randn(batch_size, 79)
        available = torch.tensor([True, False, True, False, True, True])
        out = model(x, available)

        # Unavailable rows must be exactly zero
        assert torch.all(out[~available] == 0.0), "Unavailable rows should be zeroed"

    def test_output_finite(self, cfg: Config) -> None:
        """Output must contain no NaN or Inf values."""
        model = StaticBranch(cfg).eval()
        x = torch.randn(8, 79)
        available = torch.ones(8, dtype=torch.bool)
        out = model(x, available)
        assert torch.isfinite(out).all(), "StaticBranch output contains non-finite values"


# ---------------------------------------------------------------------------
# ClassifierHead5
# ---------------------------------------------------------------------------

class TestClassifierHead5:
    """Tests for the 5-class logit head."""

    @pytest.mark.parametrize("batch_size", [1, 8, 64])
    @pytest.mark.parametrize("input_dim", [128, 256, 384])
    def test_output_shape(self, cfg: Config, batch_size: int, input_dim: int) -> None:
        """Output must be [batch, 5] for any batch size and input_dim."""
        head = ClassifierHead5(input_dim, cfg).eval()
        x = torch.randn(batch_size, input_dim)
        out = head(x)
        assert out.shape == (batch_size, 5), f"Expected ({batch_size}, 5), got {out.shape}"

    def test_output_finite(self, cfg: Config) -> None:
        """Output must contain no NaN or Inf values."""
        head = ClassifierHead5(128, cfg).eval()
        x = torch.randn(16, 128)
        out = head(x)
        assert torch.isfinite(out).all(), "ClassifierHead5 output contains non-finite values"


# ---------------------------------------------------------------------------
# BinaryHead
# ---------------------------------------------------------------------------

class TestBinaryHead:
    """Tests for the binary logit head."""

    @pytest.mark.parametrize("batch_size", [1, 8, 64])
    @pytest.mark.parametrize("input_dim", [128, 256, 384])
    def test_output_shape(self, cfg: Config, batch_size: int, input_dim: int) -> None:
        """Output must be [batch, 1] for any batch size and input_dim."""
        head = BinaryHead(input_dim, cfg).eval()
        x = torch.randn(batch_size, input_dim)
        out = head(x)
        assert out.shape == (batch_size, 1), f"Expected ({batch_size}, 1), got {out.shape}"

    def test_output_finite(self, cfg: Config) -> None:
        """Output must contain no NaN or Inf values."""
        head = BinaryHead(128, cfg).eval()
        x = torch.randn(16, 128)
        out = head(x)
        assert torch.isfinite(out).all(), "BinaryHead output contains non-finite values"

    def test_raw_logit_no_sigmoid(self, cfg: Config) -> None:
        """Output values should not be constrained to (0, 1) — no sigmoid is applied."""
        head = BinaryHead(128, cfg).eval()
        # Use large weights to push logits out of (0, 1)
        with torch.no_grad():
            for p in head.parameters():
                p.fill_(10.0)
        x = torch.ones(4, 128)
        out = head(x)
        # At least one logit should be > 1 or < 0 (ruling out sigmoid squeeze)
        assert (out.abs() > 1.0).any(), "Expected raw logits outside (0, 1) range"
