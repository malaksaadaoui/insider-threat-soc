"""
Reproducibility utilities.

Call ``set_all_seeds(seed)`` once at the top of every training script or
notebook section to ensure deterministic behaviour across Python, NumPy,
and PyTorch (CPU + CUDA).
"""

import random

import numpy as np
import torch


def set_all_seeds(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch.

    Also configures cuDNN for deterministic operation.

    Args:
        seed: Integer seed value (default 42, matching ``Config.SEED``).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
