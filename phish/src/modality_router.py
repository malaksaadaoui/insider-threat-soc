"""
Phish360 — Modality Router

Determines which modalities are available and valid for a given request,
then selects the appropriate inference pathway.

Rules
-----
- Early Fusion requires all three modalities (text + image + metadata).
- Late Fusion supports all 7 non-empty modality subsets.
- If no valid pathway exists → return insufficient_data.
- A modality is "valid" only when its content passes minimum quality checks.
  Missing data is never silently substituted with zeros.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from .schemas import Modality, ModelType


# ---------------------------------------------------------------------------
# Minimum quality thresholds
# ---------------------------------------------------------------------------

# Minimum non-whitespace characters in the URL
MIN_URL_CHARS = 5
# Minimum non-whitespace characters in the HTML
MIN_HTML_CHARS = 10
# Minimum non-zero pixel fraction in a decoded image (black images are invalid)
MIN_IMAGE_NON_BLACK_FRACTION = 0.01

# Mapping from frozenset of modalities → supported ModelType (Late Fusion pathways)
_LATE_FUSION_ROUTES: Dict[FrozenSet[Modality], ModelType] = {
    frozenset({Modality.TEXT, Modality.IMAGE, Modality.METADATA}): ModelType.LATE_FUSION_ALL,
    frozenset({Modality.TEXT, Modality.IMAGE}):                     ModelType.LATE_FUSION_TEXT_IMAGE,
    frozenset({Modality.TEXT, Modality.METADATA}):                  ModelType.LATE_FUSION_TEXT_META,
    frozenset({Modality.IMAGE, Modality.METADATA}):                 ModelType.LATE_FUSION_IMAGE_META,
    frozenset({Modality.TEXT}):                                     ModelType.LATE_FUSION_TEXT_ONLY,
    frozenset({Modality.IMAGE}):                                    ModelType.LATE_FUSION_IMAGE_ONLY,
    frozenset({Modality.METADATA}):                                 ModelType.LATE_FUSION_META_ONLY,
}

# All three modalities required for Early Fusion
_EARLY_FUSION_REQUIRED: FrozenSet[Modality] = frozenset(
    {Modality.TEXT, Modality.IMAGE, Modality.METADATA}
)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_text(url: Optional[str], html: Optional[str]) -> bool:
    """URL alone is sufficient for the text modality."""
    if url is None:
        return False
    return len(url.strip()) >= MIN_URL_CHARS


def _validate_html(html: Optional[str]) -> bool:
    if html is None:
        return False
    return len(html.strip()) >= MIN_HTML_CHARS


def _validate_image(screenshot_b64: Optional[str]) -> bool:
    """
    Validate that the base64 image decodes correctly and is not all black.
    Returns False for empty strings, decode failures, or black images.
    """
    if not screenshot_b64:
        return False
    try:
        import base64
        import io
        import numpy as np
        from PIL import Image

        raw = base64.b64decode(screenshot_b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        arr = np.array(img, dtype=np.float32)
        non_black_frac = float((arr > 5).any(axis=2).mean())
        return non_black_frac >= MIN_IMAGE_NON_BLACK_FRACTION
    except Exception:
        return False


def _validate_metadata(url: Optional[str]) -> bool:
    """Metadata can always be derived from a valid URL."""
    return _validate_text(url, None)


# ---------------------------------------------------------------------------
# Public routing function
# ---------------------------------------------------------------------------

def route_request(
    url: Optional[str],
    html: Optional[str],
    screenshot_b64: Optional[str],
    prefer_early_fusion: bool = True,
    force_model: Optional[ModelType] = None,
) -> Tuple[Set[Modality], Optional[ModelType], str]:
    """
    Determine available modalities and select the inference pathway.

    Parameters
    ----------
    url              : raw URL string
    html             : raw HTML string (may be None)
    screenshot_b64   : base64-encoded screenshot (may be None)
    prefer_early_fusion : if True, use Early Fusion when all modalities valid
    force_model      : override automatic selection if set

    Returns
    -------
    (valid_modalities, selected_model_type, reason_string)

    selected_model_type is None when no pathway is available.
    """
    valid: Set[Modality] = set()

    # --- Check text ---
    if _validate_text(url, html):
        valid.add(Modality.TEXT)

    # --- Check image ---
    if _validate_image(screenshot_b64):
        valid.add(Modality.IMAGE)

    # --- Check metadata (requires URL) ---
    if _validate_metadata(url):
        valid.add(Modality.METADATA)

    if not valid:
        return valid, None, "No valid modalities found."

    # --- Forced override ---
    if force_model is not None:
        required = _required_modalities(force_model)
        missing  = required - valid
        if missing:
            reason = (
                f"Force model {force_model.value} requires "
                f"{[m.value for m in missing]} but those modalities are invalid."
            )
            return valid, None, reason
        return valid, force_model, f"Forced: {force_model.value}"

    # --- Early Fusion takes priority when all modalities present ---
    if prefer_early_fusion and valid >= _EARLY_FUSION_REQUIRED:
        return valid, ModelType.EARLY_FUSION, "All modalities valid → Early Fusion."

    # --- Late Fusion: exact match first, then largest valid subset ---
    key = frozenset(valid)
    if key in _LATE_FUSION_ROUTES:
        model_type = _LATE_FUSION_ROUTES[key]
        return valid, model_type, f"Late Fusion pathway: {model_type.value}"

    # Fallback: find the largest supported subset of valid modalities
    best_key = max(
        (k for k in _LATE_FUSION_ROUTES if k <= key),
        key=len,
        default=None,
    )
    if best_key is not None:
        model_type = _LATE_FUSION_ROUTES[best_key]
        return valid, model_type, f"Late Fusion (best subset): {model_type.value}"

    return valid, None, "No supported pathway for the available modalities."


def _required_modalities(model_type: ModelType) -> Set[Modality]:
    """Return the set of modalities required by a given model type."""
    _REQUIREMENTS = {
        ModelType.EARLY_FUSION:            {Modality.TEXT, Modality.IMAGE, Modality.METADATA},
        ModelType.LATE_FUSION_ALL:         {Modality.TEXT, Modality.IMAGE, Modality.METADATA},
        ModelType.LATE_FUSION_TEXT_IMAGE:  {Modality.TEXT, Modality.IMAGE},
        ModelType.LATE_FUSION_TEXT_META:   {Modality.TEXT, Modality.METADATA},
        ModelType.LATE_FUSION_IMAGE_META:  {Modality.IMAGE, Modality.METADATA},
        ModelType.LATE_FUSION_TEXT_ONLY:   {Modality.TEXT},
        ModelType.LATE_FUSION_IMAGE_ONLY:  {Modality.IMAGE},
        ModelType.LATE_FUSION_META_ONLY:   {Modality.METADATA},
    }
    return _REQUIREMENTS.get(model_type, set())
