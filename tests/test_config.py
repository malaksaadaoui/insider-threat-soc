"""
Tests for Config serialization round-trip.

**Validates: Requirements 0.2**
"""

import sys
import os

# Ensure src/ is on the path when running from project root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from config import Config


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_config_defaults():
    cfg = Config()
    assert cfg.NUM_CLASSES == 5
    assert len(cfg.CLASS_NAMES) == 5
    assert cfg.BASE_DIR == "/kaggle/input/multimodal-cic-andmal2020"
    assert cfg.EMBED_DIM == 128


def test_default_config_roundtrip():
    """The default Config must survive a JSON serialization round-trip."""
    cfg = Config()
    assert Config.from_json(cfg.to_json()) == cfg


def test_class_names_preserved_as_tuple():
    """CLASS_NAMES must come back as a tuple, not a list, after round-trip."""
    cfg = Config()
    restored = Config.from_json(cfg.to_json())
    assert isinstance(restored.CLASS_NAMES, tuple)
    assert restored.CLASS_NAMES == cfg.CLASS_NAMES


# ---------------------------------------------------------------------------
# Property-based test
# ---------------------------------------------------------------------------

config_strategy = st.builds(
    Config,
    SEED=st.integers(min_value=0, max_value=10_000),
    BATCH_SIZE=st.integers(min_value=1, max_value=512),
    N_EPOCHS=st.integers(min_value=1, max_value=100),
    LR_BACKBONE=st.floats(min_value=1e-6, max_value=1e-1, allow_nan=False, allow_infinity=False),
    LR_HEAD=st.floats(min_value=1e-6, max_value=1e-1, allow_nan=False, allow_infinity=False),
    WEIGHT_DECAY=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    EMBED_DIM=st.integers(min_value=16, max_value=512),
    N_TRANSFORMER_LAYERS=st.integers(min_value=1, max_value=8),
    TRANSFORMER_NHEAD=st.integers(min_value=1, max_value=8),
    TRANSFORMER_FFN_DIM=st.integers(min_value=64, max_value=1024),
    TRANSFORMER_DROPOUT=st.floats(min_value=0.0, max_value=0.9, allow_nan=False, allow_infinity=False),
    DROPOUT=st.floats(min_value=0.0, max_value=0.9, allow_nan=False, allow_infinity=False),
    FOCAL_GAMMA=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    BINARY_LOSS_LAMBDA=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    MODALITY_DROPOUT_PROB=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    DEBUG_SUBSET=st.integers(min_value=0, max_value=10_000),
    MAX_SEQ_LEN=st.integers(min_value=16, max_value=2048),
    MIN_TOKEN_FREQ=st.integers(min_value=1, max_value=10),
    VAL_FRACTION=st.floats(min_value=0.05, max_value=0.5, allow_nan=False, allow_infinity=False),
    ACCUM_STEPS=st.integers(min_value=1, max_value=16),
    LR_PATIENCE=st.integers(min_value=1, max_value=20),
    LR_FACTOR=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
    USE_1DCNN=st.booleans(),
    USE_ATTENTION_GATING=st.booleans(),
    USE_BINARY_HEAD=st.booleans(),
)


@given(cfg=config_strategy)
@settings(max_examples=100)
def test_config_roundtrip_property(cfg: Config):
    """
    For any valid Config, serialising to JSON and deserialising must produce
    an equal Config instance.

    **Validates: Requirements 0.2**
    """
    restored = Config.from_json(cfg.to_json())
    assert restored == cfg
