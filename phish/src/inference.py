"""
Phish360 — Inference Engine

Single entry point for all predictions.  Handles:
  - Input validation
  - Modality routing
  - Model loading and caching
  - Preprocessing
  - Prediction + calibration
  - Structured response building

Usage
-----
    from src.inference import InferenceEngine

    engine = InferenceEngine(models_dir="models/checkpoints")
    response = engine.predict(url="https://example.com", html="...", screenshot_b64="...")
"""
from __future__ import annotations

import datetime
import traceback
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .calibration import TemperatureCalibrator, find_optimal_threshold
from .modality_router import route_request
from .preprocessing import (
    build_text_input,
    extract_metadata_features,
    load_image_from_b64,
    load_preprocessing_config,
    _build_image_transforms,
)
from .schemas import (
    AnalysisRequest,
    AnalysisResponse,
    Modality,
    ModelType,
    Prediction,
    RiskLevel,
)


# ---------------------------------------------------------------------------
# Risk level thresholds
# ---------------------------------------------------------------------------
RISK_HIGH   = 0.75
RISK_MEDIUM = 0.45


def _probability_to_risk(prob: float) -> RiskLevel:
    if prob >= RISK_HIGH:
        return RiskLevel.HIGH
    elif prob >= RISK_MEDIUM:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


# ---------------------------------------------------------------------------
# Inference Engine
# ---------------------------------------------------------------------------

class InferenceEngine:
    """
    Loads and caches model weights.  Call predict() for each request.

    models_dir must contain the following after training:
        early_fusion_best.pth
        text_model_best.pth
        image_model_best.pth
        metadata_model_best.pth
        preprocessing_config.json
        metadata_scaler.pkl
        thresholds.json         (optional — written by evaluation notebook)
        calibration_ef.json     (optional — temperature for Early Fusion)
        calibration_lf.json     (optional — temperature for Late Fusion)
        late_fusion_model.pt    (optional — self-contained Late Fusion bundle)

    When late_fusion_model.pt is present it is used for the full
    text+image+metadata Late Fusion pathway; the averaged three-checkpoint
    design below is only a fallback.
    """

    def __init__(
        self,
        models_dir: str = "models/checkpoints",
        device: Optional[str] = None,
    ):
        self.models_dir = Path(models_dir)
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Lazy-loaded models
        self._early_fusion   = None
        self._text_model     = None
        self._image_model    = None
        self._metadata_model = None
        self._late_bundle    = None
        self._late_bundle_tried = False

        # Preprocessing
        self._scaler         = None
        self._preproc_config = None
        self._transform      = _build_image_transforms(augment=False)

        # Calibrators (default: identity)
        self._cal_ef = TemperatureCalibrator(1.0)
        self._cal_lf = TemperatureCalibrator(1.0)

        # Thresholds (default: 0.5)
        self._thresholds: Dict[str, float] = {}

        self._load_configs()

    # --- Configuration loading ---

    def _load_configs(self) -> None:
        try:
            self._scaler, self._preproc_config = load_preprocessing_config(self.models_dir)
        except Exception:
            pass  # Will use raw features without scaling

        cal_ef_path = self.models_dir / "calibration_ef.json"
        if cal_ef_path.exists():
            self._cal_ef = TemperatureCalibrator.load(cal_ef_path)

        cal_lf_path = self.models_dir / "calibration_lf.json"
        if cal_lf_path.exists():
            self._cal_lf = TemperatureCalibrator.load(cal_lf_path)

        thresh_path = self.models_dir / "thresholds.json"
        if thresh_path.exists():
            import json
            with open(thresh_path) as f:
                self._thresholds = json.load(f)

    # --- Model loading ---

    def _load_early_fusion(self):
        if self._early_fusion is not None:
            return self._early_fusion

        from .models import EarlyFusionModel, ImageEncoder, MetadataEncoder, TextEncoder

        n_meta = (
            self._preproc_config.get("n_metadata_features", 14)
            if self._preproc_config else 14
        )
        text_enc  = TextEncoder(freeze_layers="all")
        image_enc = ImageEncoder(freeze_layers="all")
        meta_enc  = MetadataEncoder(input_dim=n_meta)

        model = EarlyFusionModel(text_enc, image_enc, meta_enc).to(self.device)
        ckpt  = self.models_dir / "early_fusion_best.pth"
        if ckpt.exists():
            state = torch.load(ckpt, map_location=self.device)
            model.load_state_dict(state)
        model.eval()
        self._early_fusion = model
        return model

    def _load_unimodal(self, modality: str):
        attr = f"_{modality}_model"
        if getattr(self, attr) is not None:
            return getattr(self, attr)

        from .models import ImageEncoder, MetadataEncoder, TextEncoder, UnimodalClassifier

        n_meta = (
            self._preproc_config.get("n_metadata_features", 14)
            if self._preproc_config else 14
        )

        if modality == "text":
            enc   = TextEncoder(freeze_layers="all")
            model = UnimodalClassifier(enc, hidden_dim=256)
        elif modality == "image":
            enc   = ImageEncoder(freeze_layers="all")
            model = UnimodalClassifier(enc, hidden_dim=256)
        else:
            enc   = MetadataEncoder(input_dim=n_meta)
            model = UnimodalClassifier(enc, hidden_dim=128)

        model = model.to(self.device)
        ckpt  = self.models_dir / f"{modality}_model_best.pth"
        if ckpt.exists():
            state = torch.load(ckpt, map_location=self.device)
            model.load_state_dict(state)
        model.eval()
        setattr(self, attr, model)
        return model

    def _load_late_fusion(self):
        """Load the self-contained Late Fusion bundle, or None if unavailable."""
        if self._late_bundle is not None or self._late_bundle_tried:
            return self._late_bundle

        self._late_bundle_tried = True
        path = self.models_dir / "late_fusion_model.pt"
        if not path.exists():
            return None
        try:
            from .late_fusion import LateFusionBundle
            self._late_bundle = LateFusionBundle(path, device=self.device)
        except Exception:
            self._late_bundle = None
        return self._late_bundle

    # --- Preprocessing ---

    def _preprocess_metadata(self, url: str) -> torch.Tensor:
        raw = extract_metadata_features(url)
        if self._scaler is not None:
            raw = self._scaler.transform(raw.reshape(1, -1)).squeeze(0)
        return torch.tensor(raw, dtype=torch.float32).unsqueeze(0).to(self.device)

    def _preprocess_image(self, screenshot_b64: Optional[str]) -> torch.Tensor:
        if screenshot_b64:
            tensor, _ = load_image_from_b64(screenshot_b64, self._transform)
        else:
            # Black image — caller should check modality validity first
            tensor = torch.zeros(3, 224, 224)
        return tensor.unsqueeze(0).to(self.device)

    # --- Prediction ---

    def predict(
        self,
        url: str,
        html: Optional[str] = None,
        screenshot_b64: Optional[str] = None,
        force_model: Optional[ModelType] = None,
    ) -> AnalysisResponse:
        """
        Run the full inference pipeline for a single URL.

        Returns an AnalysisResponse.  Never raises — errors are caught and
        returned as AnalysisResponse with status="error".
        """
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")

        try:
            # 1. Route
            valid_modalities, model_type, reason = route_request(
                url=url,
                html=html,
                screenshot_b64=screenshot_b64,
                prefer_early_fusion=False,
                force_model=force_model,
            )

            if model_type is None:
                return AnalysisResponse.insufficient(url=url, reason=reason)

            # Late-fusion pathways other than the bundled full model rely on
            # per-modality checkpoints.  Report insufficient data when those
            # files are missing rather than scoring with untrained weights.
            if model_type not in (ModelType.EARLY_FUSION, ModelType.LATE_FUSION_ALL):
                missing = sorted(
                    m.value for m in self._model_modalities(model_type)
                    if not (self.models_dir / f"{m.value}_model_best.pth").exists()
                )
                if missing:
                    return AnalysisResponse.insufficient(
                        url=url,
                        reason=(
                            f"Late-fusion pathway '{model_type.value}' requires "
                            f"{missing} checkpoints, which are not available."
                        ),
                    )

            modalities_used = list(valid_modalities)

            # 2. Prepare inputs
            text_input = build_text_input(url, html)
            meta_tensor = self._preprocess_metadata(url)
            img_tensor  = self._preprocess_image(screenshot_b64)

            # 3. Run model
            with torch.inference_mode():
                raw_prob, calibrated_prob, threshold = self._run_model(
                    model_type, text_input, img_tensor, meta_tensor, url
                )

            # 4. Classify
            prediction = (
                Prediction.PHISHING if calibrated_prob >= threshold
                else Prediction.LEGITIMATE
            )
            risk = _probability_to_risk(calibrated_prob)

            return AnalysisResponse(
                status="success",
                prediction=prediction,
                probability=round(raw_prob, 4),
                calibrated_probability=round(calibrated_prob, 4),
                model_used=model_type,
                modalities_used=modalities_used,
                risk_level=risk,
                threshold_used=threshold,
                url=url,
                timestamp=timestamp,
            )

        except Exception as e:
            return AnalysisResponse.error(
                url=url,
                reason=f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
            )

    def _run_model(
        self,
        model_type: ModelType,
        text_input: str,
        img_tensor: torch.Tensor,
        meta_tensor: torch.Tensor,
        url: str,
    ):
        """Returns (raw_prob, calibrated_prob, threshold)."""
        if model_type == ModelType.EARLY_FUSION:
            threshold = self._thresholds.get(model_type.value, 0.5)
            model  = self._load_early_fusion()
            logits = model([text_input], img_tensor, meta_tensor)
            probs  = F.softmax(logits, dim=1)
            raw    = float(probs[0, 1].cpu())
            cal    = self._cal_ef.calibrate(raw)
            return raw, cal, threshold

        # --- Late Fusion: bundled full model (stacking across all modalities) ---
        if model_type == ModelType.LATE_FUSION_ALL:
            bundle = self._load_late_fusion()
            if bundle is not None:
                score = bundle.predict(url=url, text=text_input, image_tensor=img_tensor)["score"]
                # The stacking output is already the calibrated decision score.
                return score, score, bundle.threshold

        # --- Late Fusion: averaged unimodal fallback ---
        threshold = self._thresholds.get(model_type.value, 0.5)
        prob_sum    = 0.0
        prob_count  = 0

        if Modality.TEXT in self._model_modalities(model_type):
            m = self._load_unimodal("text")
            logits = m([text_input])
            prob_sum  += float(F.softmax(logits, dim=1)[0, 1].cpu())
            prob_count += 1

        if Modality.IMAGE in self._model_modalities(model_type):
            m = self._load_unimodal("image")
            logits = m(img_tensor)
            prob_sum  += float(F.softmax(logits, dim=1)[0, 1].cpu())
            prob_count += 1

        if Modality.METADATA in self._model_modalities(model_type):
            m = self._load_unimodal("metadata")
            logits = m(meta_tensor)
            prob_sum  += float(F.softmax(logits, dim=1)[0, 1].cpu())
            prob_count += 1

        raw = prob_sum / max(prob_count, 1)
        cal = self._cal_lf.calibrate(raw)
        return raw, cal, threshold

    @staticmethod
    def _model_modalities(model_type: ModelType):
        from .modality_router import _required_modalities
        return _required_modalities(model_type)
