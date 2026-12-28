"""
Phish360 — Late Fusion bundle integration.

Loads the self-contained bundle produced by ``late-multi-model.ipynb``
(``models/checkpoints/late_fusion_model.pt``) and reproduces its serving
behaviour: three independently-trained modality models whose probabilities are
combined with a fitted logistic-regression ("stacking") fusion.

The bundle's architecture differs from ``src/models.py`` (which backs the Early
Fusion model and the averaged three-checkpoint Late Fusion design), so the
branch models are redefined here to match the bundle exactly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .preprocessing import extract_metadata_features

# Metadata keyword list used when the bundle was trained (late-multi-model.ipynb).
# Deliberately different from preprocessing.SUSPICIOUS_KEYWORDS so the
# n_suspicious_keywords feature matches the fitted metadata scaler.
LATE_FUSION_KEYWORDS: List[str] = [
    "login", "signin", "verify", "account", "secure", "update", "confirm",
    "banking", "paypal", "ebay", "amazon", "apple", "microsoft", "google",
    "support", "password", "credential", "wallet", "recovery", "alert",
    "suspended", "unusual", "activity",
]


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return float(np.log(p / (1.0 - p)))


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


class _TextBranch(nn.Module):
    """RoBERTa encoder + linear head (matches late-multi-model.ipynb)."""

    def __init__(self, roberta_cfg: dict):
        super().__init__()
        from transformers import AutoModel, RobertaConfig

        self.enc = AutoModel.from_config(RobertaConfig.from_dict(roberta_cfg))
        self.head = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(self.enc.config.hidden_size, 2)
        )

    def forward(self, cls_features: torch.Tensor) -> torch.Tensor:
        return self.head(cls_features)


class _ImageBranch(nn.Module):
    """ResNet50 with a 2-class head (matches late-multi-model.ipynb)."""

    def __init__(self):
        super().__init__()
        from torchvision import models

        self.net = models.resnet50(weights=None)
        self.net.fc = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(self.net.fc.in_features, 2)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net(images)


class _MetadataBranch(nn.Module):
    """Small MLP on the 14 scaled URL features (matches late-multi-model.ipynb)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2),
        )

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        return self.net(metadata)


class LateFusionBundle:
    """Loads ``late_fusion_model.pt`` and reproduces its inference pipeline."""

    def __init__(self, path, device: Optional[str] = None):
        self.path = Path(path)
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        try:
            bundle = torch.load(self.path, map_location="cpu", weights_only=True)
        except Exception:
            bundle = torch.load(self.path, map_location="cpu", weights_only=False)

        self.cfg: dict = bundle["cfg"]
        self.fusion: dict = bundle["fusion"]
        self.strategy: str = bundle.get("strategy", "stacking")
        self.threshold: float = float(bundle["threshold"])
        self.mean = np.asarray(bundle["scaler_mean"], dtype=np.float32)
        self.scale = np.asarray(bundle["scaler_scale"], dtype=np.float32)

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")

        self.text = _TextBranch(bundle["roberta_cfg"])
        self.text.load_state_dict(bundle["text_state"])
        self.image = _ImageBranch()
        self.image.load_state_dict(bundle["image_state"])
        self.metadata = _MetadataBranch(self.cfg["n_features"])
        self.metadata.load_state_dict(bundle["meta_state"])

        for module in (self.text, self.image, self.metadata):
            module.to(self.device).eval()

    # --- Modality probabilities ---

    @torch.no_grad()
    def modality_probs(
        self, url: str, text: str, image_tensor: torch.Tensor
    ) -> Dict[str, float]:
        """Return the phishing probability from each of the three branches."""
        encoded = self.tokenizer(
            [text], truncation=True, max_length=self.cfg["max_len"], return_tensors="pt"
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        cls = self.text.enc(**encoded).last_hidden_state[:, 0]
        p_text = float(F.softmax(self.text(cls), dim=-1)[0, 1])

        p_image = float(F.softmax(self.image(image_tensor.to(self.device)), dim=-1)[0, 1])

        features = extract_metadata_features(url, keywords=LATE_FUSION_KEYWORDS)
        features = (features - self.mean) / self.scale
        meta_t = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(self.device)
        p_metadata = float(F.softmax(self.metadata(meta_t), dim=-1)[0, 1])

        return {"text": p_text, "image": p_image, "metadata": p_metadata}

    # --- Fusion ---

    def fuse(self, probs: Dict[str, float]) -> float:
        """Combine modality probabilities into a single phishing score."""
        if self.strategy == "stacking":
            stack = self.fusion["stack"]
            z = float(stack["intercept"])
            for coef, modality in zip(stack["coef"], self.fusion["modalities"]):
                z += coef * _logit(probs[modality])
            return _sigmoid(z)
        raise ValueError(f"Unsupported late-fusion strategy: {self.strategy}")

    @torch.no_grad()
    def predict(self, url: str, text: str, image_tensor: torch.Tensor) -> Dict:
        """Full late-fusion prediction."""
        probs = self.modality_probs(url, text, image_tensor)
        return {"score": self.fuse(probs), "modalities": probs}
