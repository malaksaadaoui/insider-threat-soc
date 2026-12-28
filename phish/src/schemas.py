"""
Phish360 — shared data schemas for requests, responses, and internal routing.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Prediction(str, Enum):
    PHISHING = "phishing"
    LEGITIMATE = "legitimate"
    INSUFFICIENT_DATA = "insufficient_data"
    ANALYSIS_ERROR = "analysis_error"


class RiskLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


class ModelType(str, Enum):
    EARLY_FUSION = "early_fusion"
    LATE_FUSION_ALL = "late_fusion_all"
    LATE_FUSION_TEXT_IMAGE = "late_fusion_text_image"
    LATE_FUSION_TEXT_META = "late_fusion_text_metadata"
    LATE_FUSION_IMAGE_META = "late_fusion_image_metadata"
    LATE_FUSION_TEXT_ONLY = "late_fusion_text_only"
    LATE_FUSION_IMAGE_ONLY = "late_fusion_image_only"
    LATE_FUSION_META_ONLY = "late_fusion_metadata_only"


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    METADATA = "metadata"


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class AnalysisRequest(BaseModel):
    """Input to the inference engine."""
    url: str = Field(..., description="Full URL of the page to analyse.")
    html: Optional[str] = Field(None, description="Raw HTML of the page (may be truncated).")
    screenshot_b64: Optional[str] = Field(
        None,
        description="Base64-encoded PNG screenshot of the page (optional).",
    )
    force_model: Optional[ModelType] = Field(
        None,
        description="If set, override automatic model selection.",
    )

    @field_validator("url")
    @classmethod
    def url_must_be_non_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("url must not be empty")
        return v


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class ModalityContribution(BaseModel):
    """Probability and weight contributed by one modality in Late Fusion."""
    modality: Modality
    probability: float = Field(..., ge=0.0, le=1.0)
    weight: float = Field(..., ge=0.0, le=1.0)


class ExplainabilityInfo(BaseModel):
    """Optional explainability data attached to a prediction."""
    top_metadata_features: Optional[List[Dict[str, Any]]] = None
    modality_contributions: Optional[List[ModalityContribution]] = None
    image_gradcam_b64: Optional[str] = None
    text_attribution: Optional[List[Dict[str, Any]]] = None


class AnalysisResponse(BaseModel):
    """Full response from the inference engine."""
    status: str = Field(..., description="'success', 'error', or 'insufficient_data'.")
    prediction: Prediction
    probability: Optional[float] = Field(
        None,
        ge=0.0, le=1.0,
        description="Raw model probability for the phishing class.",
    )
    calibrated_probability: Optional[float] = Field(
        None,
        ge=0.0, le=1.0,
        description="Calibrated probability (temperature scaling). None if calibration not loaded.",
    )
    model_used: Optional[ModelType] = None
    modalities_used: List[Modality] = Field(default_factory=list)
    risk_level: RiskLevel = RiskLevel.UNKNOWN
    threshold_used: Optional[float] = None
    error_message: Optional[str] = None
    explainability: Optional[ExplainabilityInfo] = None
    url: Optional[str] = None
    timestamp: Optional[str] = None

    @classmethod
    def insufficient(cls, url: str = "", reason: str = "") -> "AnalysisResponse":
        return cls(
            status="insufficient_data",
            prediction=Prediction.INSUFFICIENT_DATA,
            risk_level=RiskLevel.UNKNOWN,
            error_message=reason or "Not enough valid modalities for a reliable prediction.",
            url=url,
        )

    @classmethod
    def error(cls, url: str = "", reason: str = "") -> "AnalysisResponse":
        return cls(
            status="error",
            prediction=Prediction.ANALYSIS_ERROR,
            risk_level=RiskLevel.UNKNOWN,
            error_message=reason,
            url=url,
        )


# ---------------------------------------------------------------------------
# History / monitoring schemas
# ---------------------------------------------------------------------------

class HistoryRecord(BaseModel):
    """One entry in the monitoring history store."""
    id: str
    url: str
    domain: str
    timestamp: str
    prediction: Prediction
    probability: Optional[float]
    calibrated_probability: Optional[float]
    risk_level: RiskLevel
    model_used: Optional[ModelType]
    modalities_used: List[Modality]
    flagged: bool = False
    user_dismissed: bool = False


class MonitoringConfig(BaseModel):
    """User-editable monitoring configuration."""
    enabled: bool = True
    monitored_domains: List[str] = Field(default_factory=list)
    excluded_domains: List[str] = Field(default_factory=list)
    capture_screenshots: bool = True
    alert_threshold: float = Field(0.5, ge=0.0, le=1.0)
    preferred_model: ModelType = ModelType.EARLY_FUSION
    max_history_entries: int = 500
