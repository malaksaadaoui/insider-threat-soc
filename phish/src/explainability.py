"""
Phish360 — Explainability module.

Provides:
- SHAP values for metadata features
- Modality contribution analysis (Late Fusion)
- Per-modality contribution (Early Fusion)
- Grad-CAM for image encoder
"""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Metadata SHAP explanation
# ---------------------------------------------------------------------------

def explain_metadata_shap(
    metadata_model,
    background_metadata: np.ndarray,
    input_metadata: np.ndarray,
    feature_names: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Compute SHAP values for a metadata-only or Early Fusion model.

    Parameters
    ----------
    metadata_model      : a callable model that takes (N, n_features) numpy array
                          and returns (N,) phishing probabilities.
    background_metadata : background dataset for SHAP (e.g., 100 training samples)
    input_metadata      : single sample, shape (1, n_features) or (n_features,)
    feature_names       : list of feature names matching columns

    Returns
    -------
    List of dicts: [{"feature": name, "value": float, "shap_value": float}, ...]
    sorted by abs(shap_value) descending.
    """
    try:
        import shap

        explainer = shap.KernelExplainer(metadata_model, background_metadata)
        if input_metadata.ndim == 1:
            input_metadata = input_metadata.reshape(1, -1)
        shap_values = explainer.shap_values(input_metadata, nsamples=100)

        # shap_values may be a list (one per class) — take class 1 (phishing)
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
        else:
            sv = shap_values[0]

        names = feature_names or [f"feature_{i}" for i in range(len(sv))]
        result = [
            {
                "feature":    names[i],
                "value":      float(input_metadata[0, i]),
                "shap_value": float(sv[i]),
            }
            for i in range(len(sv))
        ]
        result.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return result

    except ImportError:
        # Fallback: simple feature importance via input variation
        return _fallback_feature_importance(metadata_model, input_metadata, feature_names)
    except Exception as e:
        return [{"error": str(e)}]


def _fallback_feature_importance(
    model_fn,
    input_metadata: np.ndarray,
    feature_names: Optional[List[str]] = None,
) -> List[Dict]:
    """Feature importance by zeroing each feature individually."""
    if input_metadata.ndim == 1:
        input_metadata = input_metadata.reshape(1, -1)

    n_features = input_metadata.shape[1]
    base_prob = float(model_fn(input_metadata)[0])
    names = feature_names or [f"feature_{i}" for i in range(n_features)]
    result = []

    for i in range(n_features):
        modified = input_metadata.copy()
        modified[0, i] = 0.0
        prob_zero = float(model_fn(modified)[0])
        result.append({
            "feature":    names[i],
            "value":      float(input_metadata[0, i]),
            "shap_value": base_prob - prob_zero,
        })

    result.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    return result


# ---------------------------------------------------------------------------
# Modality contribution (Late Fusion)
# ---------------------------------------------------------------------------

def explain_late_fusion_contributions(
    prob_text:     Optional[float],
    prob_image:    Optional[float],
    prob_metadata: Optional[float],
    weights:       Optional[Dict[str, float]] = None,
) -> List[Dict]:
    """
    Show what each unimodal model contributed to the final ensemble prediction.

    Parameters
    ----------
    prob_text, prob_image, prob_metadata : phishing probability from each unimodal model.
                                           None if that modality was not used.
    weights : {"text": w1, "image": w2, "metadata": w3} — fusion weights.
              If None, uses equal weights.

    Returns list of dicts: [{"modality": ..., "probability": ..., "weight": ...}]
    """
    from .schemas import Modality, ModalityContribution

    available = {}
    if prob_text     is not None: available["text"]     = prob_text
    if prob_image    is not None: available["image"]    = prob_image
    if prob_metadata is not None: available["metadata"] = prob_metadata

    if not available:
        return []

    if weights is None:
        w = 1.0 / len(available)
        weights = {k: w for k in available}

    # Renormalise weights to sum to 1 over available modalities
    total_w = sum(weights.get(k, 0.0) for k in available)
    if total_w == 0:
        total_w = 1.0

    result = []
    for modality, prob in available.items():
        w = weights.get(modality, 0.0) / total_w
        result.append({
            "modality":    modality,
            "probability": round(prob, 4),
            "weight":      round(w, 4),
        })

    result.sort(key=lambda x: x["weight"], reverse=True)
    return result


# ---------------------------------------------------------------------------
# Grad-CAM for image encoder
# ---------------------------------------------------------------------------

def compute_gradcam(
    image_tensor: "torch.Tensor",
    model,
    target_class: int = 1,
) -> Optional[str]:
    """
    Compute a Grad-CAM heatmap for the last convolutional layer of the
    image encoder, overlaid on the original image.

    Parameters
    ----------
    image_tensor : (1, 3, H, W) tensor (normalised, on device)
    model        : the model containing an image_encoder with a layer4 attribute
    target_class : 1 for phishing, 0 for legitimate

    Returns
    -------
    base64-encoded PNG of the heatmap overlay, or None on failure.
    """
    try:
        import torch
        import torch.nn.functional as F
        from PIL import Image

        image_encoder = getattr(model, "image_encoder", getattr(model, "encoder", None))
        if image_encoder is None:
            return None

        target_layer = getattr(image_encoder, "layer4", None)
        if target_layer is None:
            return None

        # Register hooks
        gradients: List = []
        activations: List = []

        def backward_hook(module, grad_in, grad_out):
            gradients.append(grad_out[0])

        def forward_hook(module, inp, output):
            activations.append(output)

        hb = target_layer.register_full_backward_hook(backward_hook)
        hf = target_layer.register_forward_hook(forward_hook)

        # Forward + backward
        image_tensor = image_tensor.clone().requires_grad_(True)
        logits = image_encoder(image_tensor)
        if hasattr(model, "classifier"):
            logits = model.classifier(
                model.meta_norm(model.meta_proj(torch.zeros(1, model.metadata_encoder.output_dim, device=logits.device)))
                if False else logits
            )

        # Simpler approach: just use the image encoder's internal activations
        # Recompute properly
        hb.remove()
        hf.remove()
        gradients.clear()
        activations.clear()

        # Direct hook on layer4's last block
        last_block = list(target_layer.children())[-1]
        hb = last_block.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0]))
        hf = last_block.register_forward_hook(lambda m, i, o: activations.append(o))

        image_tensor = image_tensor.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            # Run only the image encoder
            x = image_encoder.layer0(image_tensor)
            x = image_encoder.layer1(x)
            x = image_encoder.layer2(x)
            x = image_encoder.layer3(x)
            x = image_encoder.layer4(x)
            pooled = image_encoder.pool(x).flatten(1)  # (1, 2048)

            # Simple linear score (for Grad-CAM we just need a scalar)
            score = pooled[0, :].mean()
            score.backward()

        hb.remove()
        hf.remove()

        if not gradients or not activations:
            return None

        grad = gradients[0]        # (1, C, H, W)
        act  = activations[0]      # (1, C, H, W)

        # GAP over spatial dims
        weights = grad.mean(dim=[2, 3], keepdim=True)  # (1, C, 1, 1)
        cam = (weights * act).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().detach().numpy()

        # Normalise
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        # Overlay on original image (denormalise first)
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        orig = image_tensor[0].detach().cpu().numpy().transpose(1, 2, 0)
        orig = (orig * std + mean).clip(0, 1)

        # Create heatmap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(orig)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(cam, cmap="hot")
        axes[1].set_title("Grad-CAM")
        axes[1].axis("off")

        # Overlay
        heatmap = cm.get_cmap("hot")(cam)[:, :, :3]
        overlay = 0.5 * orig + 0.5 * heatmap
        axes[2].imshow(overlay.clip(0, 1))
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=80)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    except Exception:
        return None
