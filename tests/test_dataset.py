"""
Unit tests for src/data/dataset.py.

All tests use synthetic in-memory data (via tmp_path) — no real dataset needed.

Covers:
  - build_sample_index: availability flags when modalities are absent
  - MultiModalDataset.__getitem__: correct tensor shapes and dtypes
  - Modality dropout: availability flags reduced with the right probability
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

# Ensure src/ is on the import path.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import Config
from src.data.dataset import MultiModalDataset, build_sample_index


# ---------------------------------------------------------------------------
# Shared synthetic-dataset helpers
# ---------------------------------------------------------------------------

HASHES = {
    "hash_adware": "adware",
    "hash_banking": "banking",
    "hash_benign": "benign",
    "hash_riskware": "riskware",
    "hash_sms": "sms",
}

FEATURE_COLS = [f"feat_{i}" for i in range(79)]


def _make_hash_to_class(base: Path) -> None:
    (base / "hash_to_class.json").write_text(
        json.dumps(HASHES), encoding="utf-8"
    )


def _make_tabular(base: Path, split: str = "train", hashes: dict | None = None) -> None:
    if hashes is None:
        hashes = HASHES
    tab_dir = base / "Tabular"
    tab_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for h in hashes:
        row = {"apk_name": h}
        row.update({col: float(i) for i, col in enumerate(FEATURE_COLS)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(tab_dir / f"{split}-tabular.csv", index=False)


def _make_sequence(base: Path, split: str = "train", hashes: dict | None = None) -> None:
    if hashes is None:
        hashes = HASHES
    seq_dir = base / "Sequence"
    seq_dir.mkdir(parents=True, exist_ok=True)
    gml = {str(i): h for i, h in enumerate(hashes)}
    data: dict = {"GMLnames": gml}
    for h in hashes:
        data[h] = f"android.api.one android.api.two {h}_call"
    (seq_dir / f"{split}-sequence.json").write_text(
        json.dumps(data), encoding="utf-8"
    )


def _make_images(base: Path, split: str = "train", hashes: dict | None = None) -> None:
    """Create small valid PNG files using PIL (1×1 white RGB pixel)."""
    from PIL import Image as PILImage
    if hashes is None:
        hashes = HASHES
    for h, cls in hashes.items():
        img_dir = base / "Image" / split / cls
        img_dir.mkdir(parents=True, exist_ok=True)
        img = PILImage.new("RGB", (4, 4), color=(255, 255, 255))
        img.save(str(img_dir / f"{h}.png"), format="PNG")


def _make_full_dataset(base: Path, split: str = "train") -> None:
    _make_hash_to_class(base)
    _make_tabular(base, split)
    _make_sequence(base, split)
    _make_images(base, split)


def _default_cfg(base: Path) -> Config:
    cfg = Config()
    cfg.BASE_DIR = str(base)
    cfg.MAX_SEQ_LEN = 16
    cfg.MODALITY_DROPOUT_PROB = 0.0  # disabled by default; override per test
    return cfg


def _default_vocab() -> dict[str, int]:
    """Minimal vocab with PAD, UNK, and the tokens used by _make_sequence."""
    return {
        "<PAD>": 0,
        "<UNK>": 1,
        "android.api.one": 2,
        "android.api.two": 3,
    }


# ---------------------------------------------------------------------------
# build_sample_index — availability flag tests
# ---------------------------------------------------------------------------


class TestBuildSampleIndex:
    def test_all_modalities_present(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        assert len(samples) == 5
        for s in samples:
            assert s["tabular_available"] is True
            assert s["image_available"] is True
            assert s["sequence_available"] is True

    def test_missing_tabular_flagged_unavailable(self, tmp_path: Path) -> None:
        """Hash present in image + sequence but absent from tabular CSV → tabular_available=False."""
        _make_hash_to_class(tmp_path)
        _make_sequence(tmp_path)
        _make_images(tmp_path)
        # No tabular CSV created → all samples tabular_available=False
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        assert len(samples) == 5  # samples NOT dropped
        for s in samples:
            assert s["tabular_available"] is False, (
                f"hash {s['hash']} should have tabular_available=False"
            )
            assert s["image_available"] is True
            assert s["sequence_available"] is True
            assert s["tabular"] is None

    def test_missing_image_flagged_unavailable(self, tmp_path: Path) -> None:
        """Hash present in tabular + sequence but absent from image dir → image_available=False."""
        _make_hash_to_class(tmp_path)
        _make_tabular(tmp_path)
        _make_sequence(tmp_path)
        # No image directory → build_image_path_index returns {}
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        assert len(samples) == 5
        for s in samples:
            assert s["image_available"] is False
            assert s["image_path"] is None
            assert s["tabular_available"] is True
            assert s["sequence_available"] is True

    def test_missing_sequence_flagged_unavailable(self, tmp_path: Path) -> None:
        """Hash present in tabular + image but absent from sequence JSON → sequence_available=False."""
        _make_hash_to_class(tmp_path)
        _make_tabular(tmp_path)
        _make_images(tmp_path)
        # No sequence JSON
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        assert len(samples) == 5
        for s in samples:
            assert s["sequence_available"] is False
            assert s["sequence"] is None

    def test_partial_tabular_missing_hash_flagged(self, tmp_path: Path) -> None:
        """One hash missing from tabular CSV → that hash has tabular_available=False."""
        _make_hash_to_class(tmp_path)
        # Tabular without hash_adware
        partial_hashes = {k: v for k, v in HASHES.items() if k != "hash_adware"}
        _make_tabular(tmp_path, hashes=partial_hashes)
        _make_sequence(tmp_path)
        _make_images(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)

        by_hash = {s["hash"]: s for s in samples}
        assert "hash_adware" in by_hash, "Sample should still appear despite missing tabular"
        adware_sample = by_hash["hash_adware"]
        assert adware_sample["tabular_available"] is False
        assert adware_sample["tabular"] is None
        # Other hashes unaffected
        assert by_hash["hash_banking"]["tabular_available"] is True

    def test_hash_absent_from_label_map_skipped(self, tmp_path: Path) -> None:
        """Hash that exists in a modality but is not in hash_to_class.json is excluded."""
        # Only 4 of the 5 hashes in the label map
        limited_labels = {k: v for k, v in HASHES.items() if k != "hash_sms"}
        (tmp_path / "hash_to_class.json").write_text(
            json.dumps(limited_labels), encoding="utf-8"
        )
        _make_tabular(tmp_path)       # all 5 hashes in tabular
        _make_sequence(tmp_path)
        _make_images(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        hashes_in_samples = {s["hash"] for s in samples}
        assert "hash_sms" not in hashes_in_samples
        assert len(samples) == 4

    def test_label_values_correct(self, tmp_path: Path) -> None:
        from src.data.loaders import CLASS_TO_IDX
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        for s in samples:
            class_name = HASHES[s["hash"]]
            assert s["label"] == CLASS_TO_IDX[class_name], (
                f"hash {s['hash']}: expected label {CLASS_TO_IDX[class_name]}, "
                f"got {s['label']}"
            )

    def test_tabular_values_are_numpy_arrays(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        for s in samples:
            if s["tabular_available"]:
                assert isinstance(s["tabular"], np.ndarray)
                assert s["tabular"].shape == (79,)
                assert s["tabular"].dtype == np.float32

    def test_image_path_is_string(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        for s in samples:
            if s["image_available"]:
                assert isinstance(s["image_path"], str)

    def test_sequence_is_string(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        for s in samples:
            if s["sequence_available"]:
                assert isinstance(s["sequence"], str)


# ---------------------------------------------------------------------------
# MultiModalDataset.__getitem__ — tensor shape tests
# ---------------------------------------------------------------------------


class TestMultiModalDatasetShapes:
    def test_tabular_tensor_shape(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        item = ds[0]
        assert item["tabular"].shape == (79,)
        assert item["tabular"].dtype == torch.float32

    def test_image_tensor_shape(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        item = ds[0]
        assert item["image"].shape == (3, 224, 224)
        assert item["image"].dtype == torch.float32

    def test_sequence_tensor_shape(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        item = ds[0]
        assert item["sequence"].shape == (cfg.MAX_SEQ_LEN,)
        assert item["sequence"].dtype == torch.long

    def test_label_is_scalar_long(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        item = ds[0]
        assert item["label"].shape == ()
        assert item["label"].dtype == torch.long
        assert 0 <= item["label"].item() < 5

    def test_availability_flags_are_bool_scalars(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        item = ds[0]
        for key in ("tabular_available", "image_available", "sequence_available"):
            assert item[key].dtype == torch.bool
            assert item[key].shape == ()

    def test_all_availability_flags_true_full_dataset(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        for i in range(len(ds)):
            item = ds[i]
            assert item["tabular_available"].item() is True
            assert item["image_available"].item() is True
            assert item["sequence_available"].item() is True

    def test_missing_tabular_returns_zero_tensor(self, tmp_path: Path) -> None:
        """When tabular is unavailable, the tensor must be all zeros."""
        _make_hash_to_class(tmp_path)
        _make_sequence(tmp_path)
        _make_images(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        item = ds[0]
        assert item["tabular_available"].item() is False
        assert torch.all(item["tabular"] == 0).item()
        assert item["tabular"].shape == (79,)

    def test_missing_image_returns_zero_tensor(self, tmp_path: Path) -> None:
        """When image is unavailable, the tensor must be zeros [3,224,224]."""
        _make_hash_to_class(tmp_path)
        _make_tabular(tmp_path)
        _make_sequence(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        item = ds[0]
        assert item["image_available"].item() is False
        assert torch.all(item["image"] == 0).item()
        assert item["image"].shape == (3, 224, 224)

    def test_missing_sequence_returns_zero_tensor(self, tmp_path: Path) -> None:
        """When sequence is unavailable, the tensor must be zeros [MAX_SEQ_LEN]."""
        _make_hash_to_class(tmp_path)
        _make_tabular(tmp_path)
        _make_images(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        item = ds[0]
        assert item["sequence_available"].item() is False
        assert torch.all(item["sequence"] == 0).item()
        assert item["sequence"].shape == (cfg.MAX_SEQ_LEN,)

    def test_sequence_oov_maps_to_unk(self, tmp_path: Path) -> None:
        """Tokens not in vocab map to UNK (index 1)."""
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        # Vocab contains only PAD and UNK — every real token is OOV.
        minimal_vocab = {"<PAD>": 0, "<UNK>": 1}
        ds = MultiModalDataset(samples, minimal_vocab, cfg, training=False)
        item = ds[0]
        seq = item["sequence"]
        # Non-pad positions should be UNK (1) since all tokens are OOV.
        # The sequence has tokens; they should not be 0 (PAD) unless padded.
        non_pad = seq[seq != 0]
        assert (non_pad == 1).all(), "OOV tokens should map to UNK=1"

    def test_sequence_truncated_to_max_seq_len(self, tmp_path: Path) -> None:
        """Sequences longer than MAX_SEQ_LEN are truncated."""
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        cfg.MAX_SEQ_LEN = 2  # very short
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        item = ds[0]
        assert item["sequence"].shape == (2,)

    def test_len_matches_sample_count(self, tmp_path: Path) -> None:
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        assert len(ds) == len(samples) == 5


# ---------------------------------------------------------------------------
# Modality dropout — statistical test
# ---------------------------------------------------------------------------


class TestModalityDropout:
    """Verify that modality dropout reduces availability flags at approximately
    the configured probability."""

    def _run_dropout_trial(
        self,
        tmp_path: Path,
        drop_prob: float,
        n_trials: int = 2000,
    ) -> dict[str, float]:
        """Return the empirical drop rate for each modality."""
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        cfg.MODALITY_DROPOUT_PROB = drop_prob
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=True)

        dropped = {"tabular": 0, "image": 0, "sequence": 0}
        total = 0
        idx = 0
        for _ in range(n_trials):
            item = ds[idx % len(ds)]
            idx += 1
            if not item["tabular_available"].item():
                dropped["tabular"] += 1
            if not item["image_available"].item():
                dropped["image"] += 1
            if not item["sequence_available"].item():
                dropped["sequence"] += 1
            total += 1

        return {k: v / total for k, v in dropped.items()}

    def test_dropout_zero_does_not_drop(self, tmp_path: Path) -> None:
        """With MODALITY_DROPOUT_PROB=0, no flags should ever be dropped."""
        rates = self._run_dropout_trial(tmp_path, drop_prob=0.0, n_trials=200)
        for modality, rate in rates.items():
            assert rate == 0.0, (
                f"With p=0.0, {modality} drop rate should be 0.0 but got {rate:.4f}"
            )

    def test_dropout_one_always_drops(self, tmp_path: Path) -> None:
        """With MODALITY_DROPOUT_PROB=1.0, every flag must be dropped on every call."""
        rates = self._run_dropout_trial(tmp_path, drop_prob=1.0, n_trials=200)
        for modality, rate in rates.items():
            assert rate == 1.0, (
                f"With p=1.0, {modality} drop rate should be 1.0 but got {rate:.4f}"
            )

    def test_dropout_rate_matches_configured_probability(self, tmp_path: Path) -> None:
        """With p=0.3, empirical drop rate should be near 0.3 within ±0.07."""
        p = 0.3
        rates = self._run_dropout_trial(tmp_path, drop_prob=p, n_trials=3000)
        tol = 0.07
        for modality, rate in rates.items():
            assert abs(rate - p) < tol, (
                f"{modality}: expected drop rate ~{p}, got {rate:.4f} "
                f"(tolerance ±{tol})"
            )

    def test_dropout_zeroes_dropped_tabular_tensor(self, tmp_path: Path) -> None:
        """When tabular is dropped, its tensor must be all zeros."""
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        cfg.MODALITY_DROPOUT_PROB = 1.0  # always drop
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=True)
        for i in range(len(ds)):
            item = ds[i]
            if not item["tabular_available"].item():
                assert torch.all(item["tabular"] == 0).item(), (
                    "Dropped tabular tensor must be all zeros"
                )

    def test_dropout_zeroes_dropped_image_tensor(self, tmp_path: Path) -> None:
        """When image is dropped, its tensor must be all zeros."""
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        cfg.MODALITY_DROPOUT_PROB = 1.0
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=True)
        for i in range(len(ds)):
            item = ds[i]
            if not item["image_available"].item():
                assert torch.all(item["image"] == 0).item(), (
                    "Dropped image tensor must be all zeros"
                )

    def test_dropout_zeroes_dropped_sequence_tensor(self, tmp_path: Path) -> None:
        """When sequence is dropped, its tensor must be all zeros."""
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        cfg.MODALITY_DROPOUT_PROB = 1.0
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=True)
        for i in range(len(ds)):
            item = ds[i]
            if not item["sequence_available"].item():
                assert torch.all(item["sequence"] == 0).item(), (
                    "Dropped sequence tensor must be all zeros"
                )

    def test_dropout_disabled_in_eval_mode(self, tmp_path: Path) -> None:
        """With training=False, dropout must not apply even if prob > 0."""
        _make_full_dataset(tmp_path)
        cfg = _default_cfg(tmp_path)
        cfg.MODALITY_DROPOUT_PROB = 1.0  # would always drop if training=True
        samples = build_sample_index("train", cfg)
        ds = MultiModalDataset(samples, _default_vocab(), cfg, training=False)
        for i in range(len(ds)):
            item = ds[i]
            assert item["tabular_available"].item() is True
            assert item["image_available"].item() is True
            assert item["sequence_available"].item() is True
