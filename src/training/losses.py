"""
Loss functions for MAMC.

FocalLoss  — multi-class focal loss with optional class weights.
CombinedLoss — focal loss + optional binary BCE loss scaled by lambda.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Multi-class focal loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma:     Focusing parameter (default 2.0 from Config.FOCAL_GAMMA).
                   Higher gamma down-weights well-classified examples more
                   aggressively.
        weight:    Class-weight tensor of shape [num_classes] (inverse frequency).
                   Passed directly to F.cross_entropy as the ``weight`` argument.
        reduction: ``'mean'`` (default) — returns a scalar loss averaged over the
                   batch; ``'sum'`` — returns the summed loss; ``'none'`` — returns
                   per-sample losses of shape [batch].
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be 'mean', 'sum', or 'none'; got '{reduction}'")
        self.gamma = gamma
        self.reduction = reduction
        # Register as a buffer so it moves with .to(device) calls.
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight: Optional[torch.Tensor] = None  # type: ignore[assignment]

    def forward(
        self,
        logits: torch.Tensor,   # [batch, num_classes]
        targets: torch.Tensor,  # [batch] LongTensor
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits:  Raw (un-normalised) class scores, shape [batch, num_classes].
            targets: Ground-truth class indices, shape [batch], dtype torch.long.

        Returns:
            Scalar loss (or per-sample tensor when reduction='none').
        """
        # Compute per-sample cross-entropy without reduction first.
        # F.cross_entropy applies log-softmax internally.
        weight = getattr(self, "weight", None)
        ce_loss = F.cross_entropy(logits, targets, weight=weight, reduction="none")

        # p_t = exp(-CE)  (probability of the correct class)
        pt = torch.exp(-ce_loss)

        # Focal modulation: (1 - p_t)^gamma
        focal_weight = (1.0 - pt) ** self.gamma
        focal_loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:  # 'none'
            return focal_loss


class CombinedLoss(nn.Module):
    """
    Combined focal loss (5-class head) + optional binary BCE loss.

    total = focal_loss + lambda * binary_bce_loss

    When ``binary_logits`` is ``None`` the binary term is skipped and the
    result equals the focal loss alone.

    Args:
        focal_loss:     A configured :class:`FocalLoss` instance.
        binary_lambda:  Scaling factor λ for the binary BCE term (default 0.3,
                        from Config.BINARY_LOSS_LAMBDA).
    """

    def __init__(
        self,
        focal_loss: FocalLoss,
        binary_lambda: float = 0.3,
    ) -> None:
        super().__init__()
        self.focal_loss = focal_loss
        self.binary_lambda = binary_lambda

    def forward(
        self,
        logits5: torch.Tensor,                      # [batch, 5]
        targets5: torch.Tensor,                     # [batch] LongTensor
        binary_logits: Optional[torch.Tensor] = None,   # [batch, 1]
        binary_targets: Optional[torch.Tensor] = None,  # [batch] float (1=malicious, 0=benign)
    ) -> torch.Tensor:
        """
        Compute the combined loss.

        Args:
            logits5:        5-class head raw scores, shape [batch, 5].
            targets5:       Ground-truth class indices, shape [batch].
            binary_logits:  Binary head raw scores (pre-sigmoid), shape [batch, 1].
                            If ``None``, the binary term is omitted.
            binary_targets: Ground-truth binary labels, shape [batch].
                            Required when ``binary_logits`` is provided.

        Returns:
            Scalar combined loss.
        """
        loss = self.focal_loss(logits5, targets5)

        if binary_logits is not None:
            if binary_targets is None:
                raise ValueError("binary_targets must be provided when binary_logits is given")
            # binary_logits: [batch, 1] → squeeze for BCE
            bce = F.binary_cross_entropy_with_logits(
                binary_logits.squeeze(1),
                binary_targets.float(),
            )
            loss = loss + self.binary_lambda * bce

        return loss
