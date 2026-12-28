"""
StaticBranch — MLP encoder for the static tabular feature vector.
"""

import torch
import torch.nn as nn

from src.config import Config


class StaticBranch(nn.Module):
    """
    MLP encoder for the static tabular features (in_dim, 400 by default).

    Architecture:
        Linear(in_dim → 256) → BatchNorm1d(256) → ReLU → Dropout(dropout)
        → Linear(256 → 128) → ReLU

    Output: FloatTensor [batch, 128]

    When ``available[i]`` is False the i-th output row is zeroed out,
    signalling the fusion layer that this modality is absent for that sample.
    """

    INPUT_DIM: int = 400  # static feature count; override via in_dim
    HIDDEN_DIM: int = 256
    OUTPUT_DIM: int = 128

    def __init__(self, cfg: Config, in_dim: int = 400) -> None:
        super().__init__()
        self.INPUT_DIM = in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, self.HIDDEN_DIM),
            nn.BatchNorm1d(self.HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(self.HIDDEN_DIM, self.OUTPUT_DIM),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x:          FloatTensor [batch, in_dim]
        available:  BoolTensor  [batch] — True when the modality is present.

        Returns
        -------
        FloatTensor [batch, 128]
            Rows where ``available`` is False are set to zero.
        """
        out = self.net(x)                             # [batch, 128]
        # Zero-out rows where the modality is unavailable.
        mask = available.unsqueeze(1).float()         # [batch, 1]
        return out * mask
