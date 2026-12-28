"""
Classification heads for MAMC.

ClassifierHead5  — 5-class softmax-compatible head (returns raw logits).
BinaryHead       — binary malicious/benign head (returns raw logit for BCEWithLogitsLoss).
"""

import torch
import torch.nn as nn

from src.config import Config


class ClassifierHead5(nn.Module):
    """
    5-class classifier head.

    Architecture:
        Linear(input_dim → 128) → ReLU → Dropout(0.3) → Linear(128 → 5)

    Output: logits FloatTensor [batch, 5]
    """

    NUM_CLASSES: int = 5
    HIDDEN_DIM: int = 128

    def __init__(self, input_dim: int, cfg: Config) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, self.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(self.HIDDEN_DIM, self.NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : FloatTensor [batch, input_dim]

        Returns
        -------
        FloatTensor [batch, 5]  — raw logits (no softmax applied).
        """
        return self.net(x)


class BinaryHead(nn.Module):
    """
    Binary malicious / benign head.

    Architecture:
        Linear(input_dim → 64) → ReLU → Linear(64 → 1)

    Output: raw logit FloatTensor [batch, 1].
    Use ``nn.BCEWithLogitsLoss``; do **not** apply sigmoid here.
    """

    HIDDEN_DIM: int = 64

    def __init__(self, input_dim: int, cfg: Config) -> None:  # noqa: ARG002
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, self.HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(self.HIDDEN_DIM, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : FloatTensor [batch, input_dim]

        Returns
        -------
        FloatTensor [batch, 1]  — raw logit (no sigmoid applied).
        """
        return self.net(x)
