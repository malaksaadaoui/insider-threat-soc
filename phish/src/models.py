"""
Phish360 — model architecture definitions shared between training notebooks
and the inference engine.

Both notebooks import from here so the architecture is defined once.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Text encoder (RoBERTa)
# ---------------------------------------------------------------------------

class TextEncoder(nn.Module):
    """
    RoBERTa-base text encoder.

    freeze_layers controls which layers are trainable:
        "all"    — freeze every RoBERTa parameter (feature-extraction only)
        "none"   — fine-tune all parameters
        "top_N"  — fine-tune only the last N transformer layers + embeddings frozen
    """

    def __init__(
        self,
        model_name: str = "roberta-base",
        freeze_layers: str = "all",
        pooling: str = "cls",          # "cls" | "mean"
        max_length: int = 512,
    ):
        super().__init__()
        from transformers import RobertaModel, RobertaTokenizerFast

        self.tokenizer  = RobertaTokenizerFast.from_pretrained(model_name)
        self.roberta    = RobertaModel.from_pretrained(model_name, add_pooling_layer=False)
        self.pooling    = pooling
        self.max_length = max_length
        self.output_dim = 768

        self._apply_freeze(freeze_layers)

    def _apply_freeze(self, freeze_layers: str) -> None:
        if freeze_layers == "all":
            for p in self.roberta.parameters():
                p.requires_grad = False
        elif freeze_layers == "none":
            pass  # All parameters trainable
        else:
            # freeze_layers = "top_N" e.g. "top_2"
            try:
                n_unfreeze = int(freeze_layers.split("_")[1])
            except (IndexError, ValueError):
                n_unfreeze = 2

            # Freeze everything first
            for p in self.roberta.parameters():
                p.requires_grad = False

            # Unfreeze last N encoder layers
            n_layers = self.roberta.config.num_hidden_layers
            for i in range(n_layers - n_unfreeze, n_layers):
                for p in self.roberta.encoder.layer[i].parameters():
                    p.requires_grad = True

            # Always unfreeze the final LayerNorm
            for p in self.roberta.embeddings.LayerNorm.parameters():
                p.requires_grad = True

    def _device(self) -> torch.device:
        return next(self.roberta.parameters()).device

    def forward(self, texts: List[str]) -> torch.Tensor:
        """
        texts: list of strings, one per batch item.
        Returns: (B, 768) float tensor.
        """
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self._device()) for k, v in encoded.items()}

        # Frozen layers: no gradient needed
        frozen = not any(p.requires_grad for p in self.roberta.parameters())
        ctx = torch.no_grad() if frozen else torch.enable_grad()

        with ctx:
            outputs = self.roberta(**encoded)

        hidden = outputs.last_hidden_state  # (B, T, 768)

        if self.pooling == "mean":
            mask = encoded["attention_mask"].unsqueeze(-1).float()  # (B, T, 1)
            summed = (hidden * mask).sum(dim=1)
            count  = mask.sum(dim=1).clamp(min=1e-9)
            return summed / count
        else:
            return hidden[:, 0, :]  # CLS token


# ---------------------------------------------------------------------------
# Image encoder (ResNet50)
# ---------------------------------------------------------------------------

class ImageEncoder(nn.Module):
    """
    ResNet50 image encoder.

    freeze_layers:
        "all"    — freeze all ResNet parameters
        "none"   — fine-tune everything
        "layer4" — freeze layers 1–3, fine-tune layer4 only
    """

    def __init__(self, freeze_layers: str = "all"):
        super().__init__()
        from torchvision import models

        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.pool   = resnet.avgpool
        self.output_dim = 2048

        self._apply_freeze(freeze_layers)

    def _apply_freeze(self, freeze_layers: str) -> None:
        if freeze_layers == "all":
            for p in self.parameters():
                p.requires_grad = False
        elif freeze_layers == "none":
            pass
        elif freeze_layers == "layer4":
            for p in self.parameters():
                p.requires_grad = False
            for p in self.layer4.parameters():
                p.requires_grad = True

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B, 3, H, W). Returns: (B, 2048)."""
        frozen = not any(p.requires_grad for p in self.parameters())
        ctx = torch.no_grad() if frozen else torch.enable_grad()

        with ctx:
            x = self.layer0(images)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.pool(x)

        return x.flatten(1)


# ---------------------------------------------------------------------------
# Metadata encoder (MLP)
# ---------------------------------------------------------------------------

class MetadataEncoder(nn.Module):
    """Small MLP for scaled URL metadata features."""

    def __init__(
        self,
        input_dim: int = 14,
        hidden_dim: int = 64,
        output_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )
        self.output_dim = output_dim

    def forward(self, metadata: torch.Tensor) -> torch.Tensor:
        return self.network(metadata)


# ---------------------------------------------------------------------------
# Early Fusion model
# ---------------------------------------------------------------------------

class EarlyFusionModel(nn.Module):
    """
    Concatenation-based Early Fusion of text, image, and metadata.

    After per-modality LayerNorm the representations are concatenated and
    passed through a 3-layer classifier.
    """

    def __init__(
        self,
        text_encoder: TextEncoder,
        image_encoder: ImageEncoder,
        metadata_encoder: MetadataEncoder,
        hidden_dim: int = 512,
        hidden_dim2: int = 256,
        dropout1: float = 0.4,
        dropout2: float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()
        self.text_encoder     = text_encoder
        self.image_encoder    = image_encoder
        self.metadata_encoder = metadata_encoder

        # Per-modality projection + normalisation
        self.text_proj  = nn.Linear(text_encoder.output_dim,     text_encoder.output_dim)
        self.image_proj = nn.Linear(image_encoder.output_dim,    image_encoder.output_dim)
        self.meta_proj  = nn.Linear(metadata_encoder.output_dim, metadata_encoder.output_dim)

        self.text_norm  = nn.LayerNorm(text_encoder.output_dim)
        self.image_norm = nn.LayerNorm(image_encoder.output_dim)
        self.meta_norm  = nn.LayerNorm(metadata_encoder.output_dim)

        combined = (
            text_encoder.output_dim
            + image_encoder.output_dim
            + metadata_encoder.output_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(combined, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout1),
            nn.Linear(hidden_dim, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout2),
            nn.Linear(hidden_dim2, num_classes),
        )

    def forward(
        self,
        texts: Optional[List[str]],
        images: Optional[torch.Tensor],
        metadata: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Forward pass. Any modality may be None (or a zero tensor) to simulate
        missing data during ablation. When None is passed, zeros are substituted
        for that modality's projected representation.
        """
        # Determine batch size from whichever input is available
        if images is not None:
            B = images.shape[0]
            dev = images.device
        elif metadata is not None:
            B = metadata.shape[0]
            dev = metadata.device
        else:
            # texts is a list — infer batch size, run on CPU first
            B = len(texts)
            dev = next(self.text_encoder.roberta.parameters()).device

        if texts is not None:
            t = self.text_norm(self.text_proj(self.text_encoder(texts)))
        else:
            t = torch.zeros(B, self.text_encoder.output_dim, device=dev)

        if images is not None:
            v = self.image_norm(self.image_proj(self.image_encoder(images)))
        else:
            v = torch.zeros(B, self.image_encoder.output_dim, device=dev)

        if metadata is not None:
            m = self.meta_norm(self.meta_proj(self.metadata_encoder(metadata)))
        else:
            m = torch.zeros(B, self.metadata_encoder.output_dim, device=dev)

        combined = torch.cat([t, v, m], dim=1)
        return self.classifier(combined)

    def predict_proba(
        self,
        texts: Optional[List[str]],
        images: Optional[torch.Tensor],
        metadata: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Returns softmax probabilities (B, 2)."""
        with torch.no_grad():
            logits = self.forward(texts, images, metadata)
        return F.softmax(logits, dim=1)


# ---------------------------------------------------------------------------
# Unimodal classifier (used as Late Fusion base models)
# ---------------------------------------------------------------------------

class UnimodalClassifier(nn.Module):
    """
    Single-modality classifier:  encoder → LayerNorm → projection → 2 classes.
    Used for the three Late Fusion branches.
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden_dim: int = 256,
        dropout: float = 0.4,
        num_classes: int = 2,
    ):
        super().__init__()
        self.encoder = encoder
        self.norm    = nn.LayerNorm(encoder.output_dim)
        self.classifier = nn.Sequential(
            nn.Linear(encoder.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, inputs) -> torch.Tensor:
        features = self.norm(self.encoder(inputs))
        return self.classifier(features)

    def predict_proba(self, inputs) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(inputs)
        return F.softmax(logits, dim=1)


# ---------------------------------------------------------------------------
# Temperature calibration wrapper
# ---------------------------------------------------------------------------

class TemperatureScaler(nn.Module):
    """
    Post-hoc probability calibration via temperature scaling.

    After training a model, fit this on the validation set by calling
    fit(logits, labels).  The single temperature parameter T is learned by
    minimising NLL.
    """

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 50,
    ) -> float:
        """Fit temperature on validation logits. Returns final NLL."""
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            scaled = logits / self.temperature.clamp(min=0.1)
            loss   = criterion(scaled, labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            final_loss = criterion(logits / self.temperature, labels).item()
        print(f"Temperature: {self.temperature.item():.4f}, NLL: {final_loss:.4f}")
        return final_loss

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(logits / self.temperature.clamp(min=0.1), dim=1)
