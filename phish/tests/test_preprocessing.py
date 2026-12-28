"""
Tests for src/preprocessing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from src.preprocessing import (
    METADATA_FEATURE_NAMES,
    build_text_input,
    extract_metadata_features,
    extract_registered_domain,
    _url_entropy,
    _clean_html,
)


# ---------------------------------------------------------------------------
# Domain extraction
# ---------------------------------------------------------------------------

def test_domain_extracts_registered_domain():
    d = extract_registered_domain("https://login.phishing.example.com/page")
    assert d == "example.com"


def test_domain_handles_simple_url():
    d = extract_registered_domain("http://google.com")
    assert "google" in d


def test_domain_fallback_on_bad_url():
    d = extract_registered_domain("not_a_url_at_all")
    assert isinstance(d, str) and len(d) > 0


# ---------------------------------------------------------------------------
# Metadata features
# ---------------------------------------------------------------------------

class TestExtractMetadataFeatures:
    def test_returns_correct_shape(self):
        feats = extract_metadata_features("https://www.example.com/path/to/page")
        assert feats.shape == (len(METADATA_FEATURE_NAMES),)

    def test_dtype_float32(self):
        feats = extract_metadata_features("https://example.com")
        assert feats.dtype == np.float32

    def test_https_flag_set(self):
        feats = extract_metadata_features("https://example.com")
        idx = METADATA_FEATURE_NAMES.index("has_https")
        assert feats[idx] == 1.0

    def test_http_flag_not_set(self):
        feats = extract_metadata_features("http://example.com")
        idx = METADATA_FEATURE_NAMES.index("has_https")
        assert feats[idx] == 0.0

    def test_url_length_matches(self):
        url = "https://example.com"
        feats = extract_metadata_features(url)
        idx = METADATA_FEATURE_NAMES.index("url_length")
        assert feats[idx] == float(len(url))

    def test_ip_address_detected(self):
        feats = extract_metadata_features("http://192.168.1.1/login")
        idx = METADATA_FEATURE_NAMES.index("has_ip")
        assert feats[idx] == 1.0

    def test_no_ip_in_normal_url(self):
        feats = extract_metadata_features("https://www.google.com/search")
        idx = METADATA_FEATURE_NAMES.index("has_ip")
        assert feats[idx] == 0.0

    def test_suspicious_keyword_counted(self):
        feats = extract_metadata_features("https://phish.com/login?redirect=banking")
        idx = METADATA_FEATURE_NAMES.index("n_suspicious_keywords")
        assert feats[idx] >= 2  # "login" and "banking"

    def test_empty_url_does_not_crash(self):
        feats = extract_metadata_features("")
        assert feats.shape == (len(METADATA_FEATURE_NAMES),)
        assert not np.any(np.isnan(feats))

    def test_very_long_url(self):
        url = "https://evil.com/" + "a" * 500
        feats = extract_metadata_features(url)
        assert not np.any(np.isnan(feats))


# ---------------------------------------------------------------------------
# URL entropy
# ---------------------------------------------------------------------------

def test_entropy_zero_for_single_char():
    assert _url_entropy("aaaaaaa") == 0.0


def test_entropy_positive_for_varied_string():
    assert _url_entropy("abcdefgh") > 0.0


def test_entropy_empty_string():
    assert _url_entropy("") == 0.0


# ---------------------------------------------------------------------------
# HTML cleaning
# ---------------------------------------------------------------------------

def test_clean_html_strips_tags():
    cleaned = _clean_html("<html><body><p>Hello world</p></body></html>")
    assert "<" not in cleaned
    assert "Hello" in cleaned


def test_clean_html_empty_input():
    assert _clean_html("") == ""


def test_clean_html_no_tags():
    text = "plain text with no HTML"
    assert _clean_html(text).strip() == text


# ---------------------------------------------------------------------------
# Text input construction
# ---------------------------------------------------------------------------

def test_build_text_input_combines_url_and_html():
    text = build_text_input("https://example.com", "<p>Content</p>")
    assert "example.com" in text
    assert "Content" in text


def test_build_text_input_truncates_url():
    long_url = "https://example.com/" + "x" * 300
    text = build_text_input(long_url, "")
    assert len(text) <= 300  # URL truncated to 256 chars + small buffer


def test_build_text_input_handles_none_html():
    text = build_text_input("https://example.com", None)
    assert "example.com" in text


def test_build_text_input_handles_empty_html():
    text = build_text_input("https://example.com", "")
    assert "example.com" in text
