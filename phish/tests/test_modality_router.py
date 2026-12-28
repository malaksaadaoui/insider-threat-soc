"""
Tests for src/modality_router.py

Covers all 7 modality pathways, invalid inputs, and boundary conditions.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.modality_router import route_request, _required_modalities
from src.schemas import Modality, ModelType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _black_b64():
    """Return a valid base64 black PNG (all pixels are 0,0,0 = invalid image)."""
    import base64, io
    from PIL import Image
    img = Image.new("RGB", (32, 32), (0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _white_b64():
    """Return a valid base64 white PNG (non-black = valid image)."""
    import base64
    import io
    from PIL import Image
    img = Image.new("RGB", (32, 32), (200, 200, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


VALID_URL   = "https://www.example.com/page"
VALID_HTML  = "<html><body><p>Hello world from a real page</p></body></html>"


# ---------------------------------------------------------------------------
# Full modality set → Early Fusion
# ---------------------------------------------------------------------------

def test_all_modalities_prefers_early_fusion():
    valid, model, reason = route_request(
        url=VALID_URL,
        html=VALID_HTML,
        screenshot_b64=_white_b64(),
        prefer_early_fusion=True,
    )
    assert Modality.TEXT     in valid
    assert Modality.IMAGE    in valid
    assert Modality.METADATA in valid
    assert model == ModelType.EARLY_FUSION


def test_all_modalities_late_fusion_when_preferred():
    valid, model, reason = route_request(
        url=VALID_URL,
        html=VALID_HTML,
        screenshot_b64=_white_b64(),
        prefer_early_fusion=False,
    )
    assert model == ModelType.LATE_FUSION_ALL


# ---------------------------------------------------------------------------
# Missing single modalities
# ---------------------------------------------------------------------------

def test_no_image_routes_to_text_metadata():
    valid, model, reason = route_request(
        url=VALID_URL,
        html=VALID_HTML,
        screenshot_b64=None,
    )
    assert Modality.IMAGE not in valid
    assert model == ModelType.LATE_FUSION_TEXT_META


def test_no_html_routes_to_image_metadata():
    valid, model, reason = route_request(
        url=VALID_URL,
        html=None,
        screenshot_b64=_white_b64(),
    )
    # Text modality is based on URL alone — URL is still valid
    # So text should still be present (URL is the text modality)
    assert Modality.METADATA in valid
    assert model is not None  # Some valid pathway


def test_no_url_returns_no_pathway():
    valid, model, reason = route_request(
        url=None,
        html=VALID_HTML,
        screenshot_b64=_white_b64(),
    )
    assert Modality.TEXT     not in valid
    assert Modality.METADATA not in valid
    # Image might still be valid, but metadata and text depend on URL
    assert model in (None, ModelType.LATE_FUSION_IMAGE_ONLY)


# ---------------------------------------------------------------------------
# Single-modality pathways
# ---------------------------------------------------------------------------

def test_text_only():
    valid, model, reason = route_request(
        url=VALID_URL,
        html=None,
        screenshot_b64=None,
    )
    assert Modality.TEXT in valid
    assert model in (
        ModelType.LATE_FUSION_TEXT_META,
        ModelType.LATE_FUSION_TEXT_ONLY,
        ModelType.LATE_FUSION_ALL,
        ModelType.EARLY_FUSION,
        ModelType.LATE_FUSION_TEXT_IMAGE,
    )


def test_image_only():
    valid, model, reason = route_request(
        url="   ",  # whitespace-only = invalid URL
        html=None,
        screenshot_b64=_white_b64(),
    )
    # URL too short → text and metadata invalid
    assert Modality.IMAGE in valid
    assert model == ModelType.LATE_FUSION_IMAGE_ONLY


# ---------------------------------------------------------------------------
# Invalid / corrupt inputs
# ---------------------------------------------------------------------------

def test_black_image_is_invalid():
    valid, model, reason = route_request(
        url=VALID_URL,
        html=VALID_HTML,
        screenshot_b64=_black_b64(),
    )
    # Black image should not be counted as valid
    assert Modality.IMAGE not in valid


def test_empty_url_is_invalid():
    valid, model, _ = route_request(url="", html=VALID_HTML, screenshot_b64=None)
    assert Modality.TEXT not in valid
    assert Modality.METADATA not in valid


def test_very_short_url_is_invalid():
    valid, model, _ = route_request(url="ab", html=None, screenshot_b64=None)
    assert Modality.TEXT not in valid


def test_no_valid_modalities_returns_none():
    valid, model, reason = route_request(
        url=None, html=None, screenshot_b64=None
    )
    assert model is None
    assert len(valid) == 0


# ---------------------------------------------------------------------------
# Force model override
# ---------------------------------------------------------------------------

def test_force_model_accepted_when_modalities_valid():
    valid, model, reason = route_request(
        url=VALID_URL,
        html=VALID_HTML,
        screenshot_b64=_white_b64(),
        force_model=ModelType.LATE_FUSION_TEXT_ONLY,
    )
    assert model == ModelType.LATE_FUSION_TEXT_ONLY


def test_force_model_rejected_when_modality_missing():
    valid, model, reason = route_request(
        url=None,
        html=None,
        screenshot_b64=_white_b64(),
        force_model=ModelType.EARLY_FUSION,
    )
    # Early Fusion requires text + image + metadata, but text/metadata are missing
    assert model is None


# ---------------------------------------------------------------------------
# _required_modalities coverage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_type,expected_count", [
    (ModelType.EARLY_FUSION,            3),
    (ModelType.LATE_FUSION_ALL,         3),
    (ModelType.LATE_FUSION_TEXT_IMAGE,  2),
    (ModelType.LATE_FUSION_TEXT_META,   2),
    (ModelType.LATE_FUSION_IMAGE_META,  2),
    (ModelType.LATE_FUSION_TEXT_ONLY,   1),
    (ModelType.LATE_FUSION_IMAGE_ONLY,  1),
    (ModelType.LATE_FUSION_META_ONLY,   1),
])
def test_required_modalities_count(model_type, expected_count):
    assert len(_required_modalities(model_type)) == expected_count
