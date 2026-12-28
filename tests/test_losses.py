"""
Unit tests for src/training/losses.py

Covers:
  - FocalLoss output is a scalar (or correct shape with reduction='none')
  - FocalLoss with gamma=0 reduces to weighted cross-entropy
  - FocalLoss is lower for high-confidence correct predictions than low-confidence ones
  - CombinedLoss with binary_logits=None returns only focal loss
  - CombinedLoss with binary_logits scales correctly by lambda
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from training.losses import CombinedLoss, FocalLoss


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BATCH = 8
NUM_CLASSES = 5


def _make_logits(batch: int = BATCH, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(batch, num_classes)


def _make_targets(batch: int = BATCH, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randint(0, num_classes, (batch,))


# ---------------------------------------------------------------------------
# FocalLoss — output shape
# ---------------------------------------------------------------------------


class TestFocalLossOutputShape:
    def test_default_reduction_returns_scalar(self) -> None:
        fl = FocalLoss(gamma=2.0)
        loss = fl(_make_logits(), _make_targets())
        assert loss.shape == torch.Size([]), "Expected scalar (0-dim) tensor"

    def test_reduction_sum_returns_scalar(self) -> None:
        fl = FocalLoss(gamma=2.0, reduction="sum")
        loss = fl(_make_logits(), _make_targets())
        assert loss.shape == torch.Size([])

    def test_reduction_none_returns_per_sample_tensor(self) -> None:
        fl = FocalLoss(gamma=2.0, reduction="none")
        loss = fl(_make_logits(), _make_targets())
        assert loss.shape == torch.Size([BATCH])

    def test_invalid_reduction_raises(self) -> None:
        with pytest.raises(ValueError, match="reduction"):
            FocalLoss(gamma=2.0, reduction="invalid")

    def test_loss_is_non_negative(self) -> None:
        fl = FocalLoss(gamma=2.0, reduction="none")
        loss = fl(_make_logits(), _make_targets())
        assert (loss >= 0).all(), "Focal loss should be non-negative"

    def test_loss_is_finite(self) -> None:
        fl = FocalLoss(gamma=2.0)
        loss = fl(_make_logits(), _make_targets())
        assert torch.isfinite(loss), "Focal loss should be finite"


# ---------------------------------------------------------------------------
# FocalLoss — gamma=0 reduces to cross-entropy
# ---------------------------------------------------------------------------


class TestFocalLossGammaZero:
    """With gamma=0, (1-p_t)^0 = 1, so focal loss should equal cross-entropy."""

    def test_matches_cross_entropy_no_weight(self) -> None:
        logits = _make_logits()
        targets = _make_targets()
        fl = FocalLoss(gamma=0.0, reduction="mean")
        ce = F.cross_entropy(logits, targets, reduction="mean")
        assert torch.allclose(fl(logits, targets), ce, atol=1e-5), (
            f"FocalLoss(gamma=0) = {fl(logits, targets).item():.6f}, "
            f"CE = {ce.item():.6f}"
        )

    def test_matches_weighted_cross_entropy(self) -> None:
        """
        FocalLoss(gamma=0, weight) with reduction='none' must produce the same
        per-sample losses as F.cross_entropy(weight=..., reduction='none').

        Note: F.cross_entropy with reduction='mean' and weights uses a
        weighted-mean (divides by sum of weights of selected classes), which
        differs from a plain mean of per-sample weighted losses.  Comparing
        per-sample values ('none' reduction) avoids this discrepancy.
        """
        logits = _make_logits()
        targets = _make_targets()
        weight = torch.tensor([1.0, 2.0, 0.5, 1.5, 0.8])
        fl = FocalLoss(gamma=0.0, weight=weight, reduction="none")
        ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
        assert torch.allclose(fl(logits, targets), ce, atol=1e-5), (
            f"Per-sample FocalLoss(gamma=0, weight) != per-sample weighted CE"
        )

    def test_reduction_sum_matches_cross_entropy(self) -> None:
        logits = _make_logits()
        targets = _make_targets()
        fl = FocalLoss(gamma=0.0, reduction="sum")
        ce = F.cross_entropy(logits, targets, reduction="sum")
        assert torch.allclose(fl(logits, targets), ce, atol=1e-5)

    def test_reduction_none_matches_cross_entropy(self) -> None:
        logits = _make_logits()
        targets = _make_targets()
        fl = FocalLoss(gamma=0.0, reduction="none")
        ce = F.cross_entropy(logits, targets, reduction="none")
        assert torch.allclose(fl(logits, targets), ce, atol=1e-5)


# ---------------------------------------------------------------------------
# FocalLoss — high-confidence correct prediction gets lower loss
# ---------------------------------------------------------------------------


class TestFocalLossDownweightsEasyExamples:
    """
    A correct prediction with high probability (easy example) should receive
    a lower focal loss than a correct prediction with low probability (hard example).
    """

    def _make_confident_logits(self, correct_class: int, confidence: float) -> torch.Tensor:
        """
        Return a [1, 5] logit tensor where the correct class has approximately
        ``confidence`` probability after softmax.  Other classes share the remainder
        equally.  Uses log(p/(1-p)) style construction via large/small logit values.
        """
        # Set correct class logit high, rest low.
        logits = torch.full((1, NUM_CLASSES), -10.0)
        logits[0, correct_class] = 10.0 if confidence > 0.5 else -10.0
        # For low confidence correct prediction: use uniform logits (each class ~20%)
        if confidence <= 0.5:
            logits = torch.zeros(1, NUM_CLASSES)
        return logits

    def test_high_confidence_loss_less_than_low_confidence(self) -> None:
        correct_class = 2
        targets = torch.tensor([correct_class])

        # High confidence: correct class logit = +10, others = -10 → p_t ≈ 1
        high_conf_logits = torch.full((1, NUM_CLASSES), -10.0)
        high_conf_logits[0, correct_class] = 10.0

        # Low confidence: uniform logits → p_t ≈ 0.2
        low_conf_logits = torch.zeros(1, NUM_CLASSES)

        fl = FocalLoss(gamma=2.0, reduction="mean")
        high_conf_loss = fl(high_conf_logits, targets)
        low_conf_loss = fl(low_conf_logits, targets)

        assert high_conf_loss < low_conf_loss, (
            f"High-confidence loss ({high_conf_loss.item():.6f}) should be less than "
            f"low-confidence loss ({low_conf_loss.item():.6f})"
        )

    def test_focal_modulation_increases_with_gamma(self) -> None:
        """
        Higher gamma down-weights easy examples more aggressively than lower gamma.

        We use *moderate* confidence logits (not extreme) so p_t stays away from 0
        and 1, keeping loss values numerically stable and making the gamma effect
        directly comparable.

        Easy example:  p_t ≈ 0.9  (logit 2.0 vs 0.0 for 5 classes)
        Hard example:  p_t ≈ 0.2  (uniform logits → each class equally likely)

        With gamma=0.5 → (1-0.9)^0.5 = 0.316, (1-0.2)^0.5 = 0.894 → ratio ≈ 2.8
        With gamma=4.0 → (1-0.9)^4   = 1e-4,  (1-0.2)^4   = 0.41  → ratio >> 2.8
        """
        correct_class = 0
        targets = torch.tensor([correct_class])

        # Easy: logit for correct class is moderately higher → p_t ≈ 0.9
        easy_logits = torch.tensor([[2.0, 0.0, 0.0, 0.0, 0.0]])

        # Hard: uniform logits → p_t ≈ 0.2
        hard_logits = torch.zeros(1, NUM_CLASSES)

        fl_low = FocalLoss(gamma=0.5, reduction="mean")
        fl_high = FocalLoss(gamma=4.0, reduction="mean")

        # Hard loss / easy loss ratio should be larger for higher gamma
        ratio_low_gamma = fl_low(hard_logits, targets) / fl_low(easy_logits, targets)
        ratio_high_gamma = fl_high(hard_logits, targets) / fl_high(easy_logits, targets)

        assert ratio_high_gamma > ratio_low_gamma, (
            f"Higher gamma should give larger hard/easy loss ratio: "
            f"gamma=4.0 ratio={ratio_high_gamma.item():.4f}, "
            f"gamma=0.5 ratio={ratio_low_gamma.item():.4f}"
        )


# ---------------------------------------------------------------------------
# CombinedLoss — without binary head
# ---------------------------------------------------------------------------


class TestCombinedLossNoBinaryHead:
    def test_no_binary_logits_equals_focal_loss(self) -> None:
        logits = _make_logits()
        targets = _make_targets()
        fl = FocalLoss(gamma=2.0, reduction="mean")
        combined = CombinedLoss(focal_loss=fl, binary_lambda=0.3)

        focal_only = fl(logits, targets)
        combined_loss = combined(logits, targets)

        assert torch.allclose(focal_only, combined_loss, atol=1e-6), (
            f"CombinedLoss without binary head ({combined_loss.item():.6f}) "
            f"should equal focal loss ({focal_only.item():.6f})"
        )

    def test_returns_scalar(self) -> None:
        fl = FocalLoss(gamma=2.0)
        combined = CombinedLoss(focal_loss=fl, binary_lambda=0.3)
        loss = combined(_make_logits(), _make_targets())
        assert loss.shape == torch.Size([])

    def test_binary_logits_without_targets_raises(self) -> None:
        fl = FocalLoss(gamma=2.0)
        combined = CombinedLoss(focal_loss=fl)
        binary_logits = torch.randn(BATCH, 1)
        with pytest.raises(ValueError, match="binary_targets"):
            combined(_make_logits(), _make_targets(), binary_logits=binary_logits)


# ---------------------------------------------------------------------------
# CombinedLoss — with binary head, lambda scaling
# ---------------------------------------------------------------------------


class TestCombinedLossWithBinaryHead:
    def _setup(self, binary_lambda: float = 0.3):
        torch.manual_seed(42)
        logits5 = _make_logits()
        targets5 = _make_targets()
        binary_logits = torch.randn(BATCH, 1)
        binary_targets = torch.randint(0, 2, (BATCH,)).float()
        fl = FocalLoss(gamma=2.0, reduction="mean")
        combined = CombinedLoss(focal_loss=fl, binary_lambda=binary_lambda)
        return logits5, targets5, binary_logits, binary_targets, fl, combined

    def test_combined_loss_equals_focal_plus_lambda_times_bce(self) -> None:
        logits5, targets5, binary_logits, binary_targets, fl, combined = self._setup(0.3)

        focal = fl(logits5, targets5)
        bce = F.binary_cross_entropy_with_logits(binary_logits.squeeze(1), binary_targets)
        expected = focal + 0.3 * bce
        actual = combined(logits5, targets5, binary_logits, binary_targets)

        assert torch.allclose(actual, expected, atol=1e-6), (
            f"Combined loss {actual.item():.6f} != focal + 0.3*bce = {expected.item():.6f}"
        )

    def test_lambda_zero_ignores_binary_term(self) -> None:
        logits5, targets5, binary_logits, binary_targets, fl, combined_zero = self._setup(0.0)
        focal = fl(logits5, targets5)
        result = combined_zero(logits5, targets5, binary_logits, binary_targets)
        assert torch.allclose(result, focal, atol=1e-6), (
            f"Lambda=0 combined ({result.item():.6f}) should equal focal ({focal.item():.6f})"
        )

    def test_larger_lambda_produces_larger_loss(self) -> None:
        logits5, targets5, binary_logits, binary_targets, fl, _ = self._setup()
        # Use different lambdas but same focal loss instance
        c_small = CombinedLoss(focal_loss=fl, binary_lambda=0.1)
        c_large = CombinedLoss(focal_loss=fl, binary_lambda=1.0)

        loss_small = c_small(logits5, targets5, binary_logits, binary_targets)
        loss_large = c_large(logits5, targets5, binary_logits, binary_targets)

        # BCE is positive so larger lambda → larger combined loss
        assert loss_large >= loss_small, (
            f"Larger lambda should produce larger combined loss: "
            f"{loss_large.item():.6f} vs {loss_small.item():.6f}"
        )

    def test_combined_loss_is_finite(self) -> None:
        logits5, targets5, binary_logits, binary_targets, _, combined = self._setup()
        loss = combined(logits5, targets5, binary_logits, binary_targets)
        assert torch.isfinite(loss)

    def test_combined_loss_is_scalar(self) -> None:
        logits5, targets5, binary_logits, binary_targets, _, combined = self._setup()
        loss = combined(logits5, targets5, binary_logits, binary_targets)
        assert loss.shape == torch.Size([])

    def test_different_lambda_scales_proportionally(self) -> None:
        """
        combined(λ1) - focal == λ1 * bce
        combined(λ2) - focal == λ2 * bce
        → ratio of (combined - focal) should equal ratio of lambdas.
        """
        logits5, targets5, binary_logits, binary_targets, fl, _ = self._setup()
        lambda1, lambda2 = 0.2, 0.6

        c1 = CombinedLoss(focal_loss=fl, binary_lambda=lambda1)
        c2 = CombinedLoss(focal_loss=fl, binary_lambda=lambda2)
        focal = fl(logits5, targets5)

        excess1 = c1(logits5, targets5, binary_logits, binary_targets) - focal
        excess2 = c2(logits5, targets5, binary_logits, binary_targets) - focal

        ratio = (excess2 / excess1).item()
        expected_ratio = lambda2 / lambda1  # 3.0
        assert abs(ratio - expected_ratio) < 1e-4, (
            f"Excess loss ratio {ratio:.4f} should equal lambda ratio {expected_ratio:.4f}"
        )
