"""
Phish360 — shared preprocessing pipeline.

All transformations are fitted on training data only.  The fitted state
(scaler, tokenizer config) is saved alongside model checkpoints so that
training and inference use identical processing.

Usage
-----
    # During training (Kaggle notebook):
    from src.preprocessing import build_preprocessing_config, preprocess_text,
                                   preprocess_image, extract_metadata

    # During inference (local):
    from src.preprocessing import load_preprocessing_config, preprocess_for_inference
"""
from __future__ import annotations

import base64
import io
import json
import math
import re
import string
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# URL truncation before passing to tokenizer
URL_MAX_CHARS = 256
# HTML truncation before concatenating with URL
HTML_MAX_CHARS = 1024
# Combined text passed to RoBERTa tokenizer
TEXT_MAX_TOKENS = 512

# Image resolution
IMAGE_SIZE = (224, 224)
# ImageNet normalisation constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Metadata feature names (order matters — must match scaler fit order)
METADATA_FEATURE_NAMES = [
    "url_length",
    "has_https",
    "n_dots",
    "n_hyphens",
    "n_slashes",
    "n_digits",
    "n_subdomains",
    "url_entropy",
    "has_ip",
    "n_at_symbols",
    "n_special_chars",
    "has_port",
    "path_depth",
    "n_suspicious_keywords",
]

# Phishing-related keywords commonly found in malicious URLs
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "verify", "account", "secure", "update", "confirm",
    "banking", "paypal", "ebay", "amazon", "apple", "microsoft", "google",
    "support", "password", "credential", "wallet", "recovery", "alert",
    "suspended", "unusual", "activity", "click", "here", "free", "prize",
]

# Pattern to detect IPv4 addresses in URLs
_IP_PATTERN = re.compile(
    r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)"
)


# ---------------------------------------------------------------------------
# Domain extraction helpers
# ---------------------------------------------------------------------------

def extract_registered_domain(url: str) -> str:
    """
    Return the registered domain (eTLD+1) using tldextract when available,
    falling back to the full netloc otherwise.

    tldextract uses the Public Suffix List so google.com and sites.google.com
    both return 'google.com', preventing domain-group leakage across splits.
    """
    try:
        import tldextract  # optional but recommended
        result = tldextract.extract(str(url))
        if result.domain and result.suffix:
            return f"{result.domain}.{result.suffix}".lower()
        # Fallback for private/IP addresses
        return (result.domain or result.suffix or str(url)[:50]).lower()
    except ImportError:
        from urllib.parse import urlparse
        parsed = urlparse(str(url))
        netloc = (parsed.netloc or parsed.path.split("/")[0]).split(":")[0]
        return netloc.lower()
    except Exception:
        return str(url)[:50].lower()


# ---------------------------------------------------------------------------
# Metadata feature extraction
# ---------------------------------------------------------------------------

def _url_entropy(url: str) -> float:
    """Shannon entropy of the URL string."""
    if not url:
        return 0.0
    counts = {}
    for ch in url:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(url)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_metadata_features(
    url: str,
    keywords: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Extract 14 URL-level metadata features.

    Returns a float32 array of shape (14,).  The order corresponds to
    METADATA_FEATURE_NAMES and must never change after the scaler is fitted.

    keywords overrides the suspicious-keyword list used for the
    n_suspicious_keywords feature (defaults to SUSPICIOUS_KEYWORDS).  It exists
    so a model trained with a different keyword list, such as the Late Fusion
    bundle, sees the same feature values it was fitted on.
    """
    url_str = str(url)
    lower = url_str.lower()
    keywords = SUSPICIOUS_KEYWORDS if keywords is None else keywords

    try:
        from urllib.parse import urlparse
        parsed = urlparse(url_str)
        hostname = parsed.hostname or ""
        path     = parsed.path or ""
        port     = parsed.port
    except Exception:
        hostname, path, port = "", "", None

    # Subdomain count: number of dot-separated parts in hostname minus 2
    # (domain + TLD), clamped to 0.
    hostname_parts = hostname.split(".") if hostname else []
    n_subdomains = max(0, len(hostname_parts) - 2)

    # Suspicious keyword count in the full URL
    n_suspicious = sum(1 for kw in keywords if kw in lower)

    # Path depth (number of non-empty path segments)
    path_depth = len([p for p in path.split("/") if p])

    features = np.array(
        [
            len(url_str),                           # url_length
            int(url_str.startswith("https")),        # has_https
            url_str.count("."),                      # n_dots
            url_str.count("-"),                      # n_hyphens
            url_str.count("/"),                      # n_slashes
            sum(c.isdigit() for c in url_str),       # n_digits
            n_subdomains,                            # n_subdomains
            _url_entropy(url_str),                   # url_entropy
            int(bool(_IP_PATTERN.search(hostname))), # has_ip
            url_str.count("@"),                      # n_at_symbols
            sum(c in string.punctuation for c in url_str),  # n_special_chars
            int(port is not None),                   # has_port
            path_depth,                              # path_depth
            n_suspicious,                            # n_suspicious_keywords
        ],
        dtype=np.float32,
    )
    return features


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def build_text_input(url: str, html: Optional[str]) -> str:
    """
    Combine URL and HTML into a single string for RoBERTa tokenisation.

    Truncation happens here (before the tokenizer) so that URL context is
    always preserved.  The tokenizer will then apply BPE-level truncation
    to fit within TEXT_MAX_TOKENS.
    """
    url_part  = str(url)[:URL_MAX_CHARS]
    html_part = _clean_html(str(html or ""))[:HTML_MAX_CHARS]
    return f"{url_part} {html_part}".strip()


def _clean_html(html: str) -> str:
    """
    Minimal HTML cleaning: strip tags, collapse whitespace.

    We deliberately keep the raw text rather than using a full DOM parser
    because BeautifulSoup is not guaranteed on Kaggle's default image.
    If BeautifulSoup is available we use it; otherwise we fall back to regex.
    """
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        # Remove script and style elements
        for tag in soup(["script", "style", "meta", "link", "noscript"]):
            tag.decompose()
        text = soup.get_text(separator=" ")
    except ImportError:
        # Regex fallback
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"&[a-zA-Z]+;", " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def _build_image_transforms(augment: bool = False):
    """
    Return a torchvision transform pipeline.

    augment=True is used during training only.
    augment=False (default) is used for validation, test, and inference.
    """
    try:
        from torchvision import transforms

        base = [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
        if augment:
            aug = [
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                transforms.RandomAffine(degrees=3, translate=(0.02, 0.02)),
            ]
            # Insert augmentation before Resize
            return transforms.Compose(aug + base)
        return transforms.Compose(base)
    except ImportError:
        return None


def load_image_from_path(
    path: Path,
    transform=None,
    return_fallback_flag: bool = False,
) -> Tuple["torch.Tensor", bool]:
    """
    Load an image from disk and apply transform.

    Returns (tensor, is_fallback).  If the file is missing or corrupt,
    returns a black-image tensor and is_fallback=True.
    """
    import torch

    is_fallback = False
    try:
        img = Image.open(path).convert("RGB")
    except (FileNotFoundError, UnidentifiedImageError, Exception):
        img = Image.new("RGB", IMAGE_SIZE, (0, 0, 0))
        is_fallback = True

    if transform is not None:
        tensor = transform(img)
    else:
        tensor = _pil_to_tensor_no_torchvision(img)

    return tensor, is_fallback


def load_image_from_b64(b64_string: str, transform=None) -> Tuple["torch.Tensor", bool]:
    """
    Decode a base64 PNG/JPEG string and apply transform.
    Returns (tensor, is_fallback).
    """
    import torch

    is_fallback = False
    try:
        raw = base64.b64decode(b64_string)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        img = Image.new("RGB", IMAGE_SIZE, (0, 0, 0))
        is_fallback = True

    if transform is not None:
        tensor = transform(img)
    else:
        tensor = _pil_to_tensor_no_torchvision(img)

    return tensor, is_fallback


def _pil_to_tensor_no_torchvision(img: Image.Image) -> "torch.Tensor":
    """Minimal PIL → normalised tensor conversion without torchvision."""
    import torch
    img = img.resize(IMAGE_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std  = np.array(IMAGENET_STD,  dtype=np.float32)
    arr  = (arr - mean) / std
    # HWC → CHW
    tensor = torch.from_numpy(arr.transpose(2, 0, 1))
    return tensor


# ---------------------------------------------------------------------------
# Preprocessing configuration persistence
# ---------------------------------------------------------------------------

def save_preprocessing_config(
    scaler,
    output_dir: Path,
    metadata_feature_names: Optional[List[str]] = None,
) -> None:
    """
    Persist the fitted StandardScaler and feature order to disk so that
    inference uses exactly the same transformation as training.
    """
    import pickle

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save scaler
    with open(output_dir / "metadata_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # Save config JSON
    config = {
        "url_max_chars":   URL_MAX_CHARS,
        "html_max_chars":  HTML_MAX_CHARS,
        "text_max_tokens": TEXT_MAX_TOKENS,
        "image_size":      list(IMAGE_SIZE),
        "imagenet_mean":   IMAGENET_MEAN,
        "imagenet_std":    IMAGENET_STD,
        "metadata_feature_names": metadata_feature_names or METADATA_FEATURE_NAMES,
        "n_metadata_features": len(metadata_feature_names or METADATA_FEATURE_NAMES),
    }
    with open(output_dir / "preprocessing_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"Preprocessing config saved to {output_dir}")


def load_preprocessing_config(config_dir: Path):
    """
    Load a previously saved scaler and preprocessing config.
    Returns (scaler, config_dict).
    """
    import pickle

    config_dir = Path(config_dir)

    with open(config_dir / "preprocessing_config.json") as f:
        config = json.load(f)

    scaler_path = config_dir / "metadata_scaler.pkl"
    if scaler_path.exists():
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
    else:
        scaler = None

    return scaler, config
