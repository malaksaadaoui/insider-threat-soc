"""
Unit tests for src/data/loaders.py.

Tests use synthetic in-memory data (temporary files via tmp_path) so the
actual Kaggle dataset is not required.

Covers:
  - load_labels
  - load_tabular
  - load_sequence_index
  - build_image_path_index
  - get_split_hashes
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src/ is on the import path.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.loaders import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    build_image_path_index,
    get_split_hashes,
    load_labels,
    load_sequence_index,
    load_tabular,
)


# ---------------------------------------------------------------------------
# Fixtures: synthetic dataset rooted at a tmp_path directory
# ---------------------------------------------------------------------------


def _make_dataset(base: Path) -> None:
    """
    Create a minimal synthetic dataset under ``base`` with 5 app hashes
    covering all five classes (one hash per class).  Provides:
      - hash_to_class.json
      - Tabular/train-tabular.csv  (5 rows × 80 columns)
      - Sequence/train-sequence.json
      - Image/train/<class>/<hash>.png  (empty files, PIL not needed)
    """
    hashes = {
        "hash_adware":   "adware",
        "hash_banking":  "banking",
        "hash_benign":   "benign",
        "hash_riskware": "riskware",
        "hash_sms":      "sms",
    }

    # hash_to_class.json
    (base / "hash_to_class.json").write_text(json.dumps(hashes), encoding="utf-8")

    # Tabular CSV: apk_name + 79 feature columns
    feature_cols = [f"feat_{i}" for i in range(79)]
    rows = []
    for h in hashes:
        row = {"apk_name": h}
        row.update({col: float(idx) for idx, col in enumerate(feature_cols)})
        rows.append(row)
    tab_dir = base / "Tabular"
    tab_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(tab_dir / "train-tabular.csv", index=False)

    # Sequence JSON: GMLnames + per-hash API-call strings
    gml_names = {str(i): h for i, h in enumerate(hashes)}
    seq_data: dict = {"GMLnames": gml_names}
    for h in hashes:
        seq_data[h] = f"android.api.one android.api.two {h}_call"
    seq_dir = base / "Sequence"
    seq_dir.mkdir(parents=True)
    (seq_dir / "train-sequence.json").write_text(
        json.dumps(seq_data), encoding="utf-8"
    )

    # Image PNGs (empty placeholder files)
    for h, cls in hashes.items():
        img_dir = base / "Image" / "train" / cls
        img_dir.mkdir(parents=True, exist_ok=True)
        (img_dir / f"{h}.png").write_bytes(b"")  # empty file, existence check only


# ---------------------------------------------------------------------------
# load_labels
# ---------------------------------------------------------------------------


class TestLoadLabels:
    def test_returns_all_hashes(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        labels = load_labels(str(tmp_path))
        assert len(labels) == 5

    def test_class_indices_correct(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        labels = load_labels(str(tmp_path))
        for class_name, expected_idx in CLASS_TO_IDX.items():
            hash_key = f"hash_{class_name}"
            assert labels[hash_key] == expected_idx, (
                f"hash '{hash_key}' should map to index {expected_idx} "
                f"but got {labels[hash_key]}"
            )

    def test_values_are_valid_indices(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        labels = load_labels(str(tmp_path))
        for h, idx in labels.items():
            assert 0 <= idx < len(CLASS_NAMES), f"Index {idx} out of range for hash {h}"

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="hash_to_class.json"):
            load_labels(str(tmp_path))

    def test_unknown_class_raises(self, tmp_path: Path) -> None:
        bad = {"hash_unknown": "unknown_class"}
        (tmp_path / "hash_to_class.json").write_text(
            json.dumps(bad), encoding="utf-8"
        )
        with pytest.raises(KeyError, match="unknown_class"):
            load_labels(str(tmp_path))


# ---------------------------------------------------------------------------
# load_tabular
# ---------------------------------------------------------------------------


class TestLoadTabular:
    def test_returns_all_hashes(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        tab = load_tabular("train", str(tmp_path))
        assert len(tab) == 5

    def test_feature_vector_shape(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        tab = load_tabular("train", str(tmp_path))
        for h, vec in tab.items():
            assert isinstance(vec, np.ndarray), f"Expected ndarray, got {type(vec)}"
            assert vec.shape == (79,), f"Expected (79,), got {vec.shape} for hash {h}"

    def test_feature_vector_dtype(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        tab = load_tabular("train", str(tmp_path))
        for h, vec in tab.items():
            assert vec.dtype == np.float32, (
                f"Expected float32, got {vec.dtype} for hash {h}"
            )

    def test_feature_values_correct(self, tmp_path: Path) -> None:
        """Feature values should match what was written to the CSV."""
        _make_dataset(tmp_path)
        tab = load_tabular("train", str(tmp_path))
        h = "hash_adware"
        # _make_dataset writes feat_i = float(i)
        expected = np.arange(79, dtype=np.float32)
        np.testing.assert_array_equal(tab[h], expected)

    def test_missing_values_filled_with_zero(self, tmp_path: Path) -> None:
        """NaN cells in the CSV must be filled with 0.0."""
        tab_dir = tmp_path / "Tabular"
        tab_dir.mkdir(parents=True)
        feature_cols = [f"feat_{i}" for i in range(79)]
        row = {"apk_name": "hash_x"}
        row.update({col: (float("nan") if i % 2 == 0 else 1.0)
                    for i, col in enumerate(feature_cols)})
        pd.DataFrame([row]).to_csv(tab_dir / "train-tabular.csv", index=False)

        tab = load_tabular("train", str(tmp_path))
        vec = tab["hash_x"]
        # Even-indexed features were NaN → should be 0.0
        for i, val in enumerate(vec):
            expected_val = 0.0 if i % 2 == 0 else 1.0
            assert val == pytest.approx(expected_val), (
                f"Feature {i}: expected {expected_val}, got {val}"
            )

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_tabular("train", str(tmp_path))

    def test_missing_apk_name_column_raises(self, tmp_path: Path) -> None:
        tab_dir = tmp_path / "Tabular"
        tab_dir.mkdir(parents=True)
        # Write CSV without apk_name column
        df = pd.DataFrame({f"feat_{i}": [1.0] for i in range(79)})
        df.to_csv(tab_dir / "train-tabular.csv", index=False)
        with pytest.raises(ValueError, match="apk_name"):
            load_tabular("train", str(tmp_path))

    def test_wrong_feature_count_raises(self, tmp_path: Path) -> None:
        tab_dir = tmp_path / "Tabular"
        tab_dir.mkdir(parents=True)
        # Only 10 feature columns instead of 79
        df = pd.DataFrame(
            {"apk_name": ["h1"], **{f"feat_{i}": [1.0] for i in range(10)}}
        )
        df.to_csv(tab_dir / "train-tabular.csv", index=False)
        with pytest.raises(ValueError, match="79"):
            load_tabular("train", str(tmp_path))

    def test_apk_name_not_in_feature_vector(self, tmp_path: Path) -> None:
        """The apk_name string must not appear inside the numeric feature vector."""
        _make_dataset(tmp_path)
        tab = load_tabular("train", str(tmp_path))
        # Feature vector should be pure float32; we just check it has no nan/inf
        for h, vec in tab.items():
            assert np.all(np.isfinite(vec)), f"Non-finite values in features for {h}"


# ---------------------------------------------------------------------------
# load_sequence_index
# ---------------------------------------------------------------------------


class TestLoadSequenceIndex:
    def test_returns_all_hashes(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        seq = load_sequence_index("train", str(tmp_path))
        assert len(seq) == 5

    def test_values_are_strings(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        seq = load_sequence_index("train", str(tmp_path))
        for h, s in seq.items():
            assert isinstance(s, str), f"Expected str for hash {h}, got {type(s)}"

    def test_sequence_content_correct(self, tmp_path: Path) -> None:
        """Sequence string should contain the hash-specific suffix from _make_dataset."""
        _make_dataset(tmp_path)
        seq = load_sequence_index("train", str(tmp_path))
        for h in seq:
            assert f"{h}_call" in seq[h], (
                f"Expected '{h}_call' in sequence for hash {h}"
            )

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_sequence_index("train", str(tmp_path))

    def test_missing_gmlnames_key_raises(self, tmp_path: Path) -> None:
        seq_dir = tmp_path / "Sequence"
        seq_dir.mkdir(parents=True)
        # JSON without GMLnames key
        (seq_dir / "train-sequence.json").write_text(
            json.dumps({"hash_a": "some.api.call"}), encoding="utf-8"
        )
        with pytest.raises(KeyError, match="GMLnames"):
            load_sequence_index("train", str(tmp_path))

    def test_hash_absent_from_top_level_is_skipped(self, tmp_path: Path) -> None:
        """Hashes in GMLnames but missing as top-level keys are excluded."""
        seq_dir = tmp_path / "Sequence"
        seq_dir.mkdir(parents=True)
        seq_data = {
            "GMLnames": {"0": "hash_present", "1": "hash_ghost"},
            "hash_present": "api.call.one",
            # hash_ghost is intentionally absent as a top-level key
        }
        (seq_dir / "train-sequence.json").write_text(
            json.dumps(seq_data), encoding="utf-8"
        )
        seq = load_sequence_index("train", str(tmp_path))
        assert "hash_present" in seq
        assert "hash_ghost" not in seq


# ---------------------------------------------------------------------------
# build_image_path_index
# ---------------------------------------------------------------------------


class TestBuildImagePathIndex:
    def test_returns_all_existing_images_with_label_map(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        label_map = load_labels(str(tmp_path))
        img_index = build_image_path_index("train", str(tmp_path), label_map)
        assert len(img_index) == 5

    def test_returns_all_existing_images_without_label_map(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        img_index = build_image_path_index("train", str(tmp_path), label_map=None)
        assert len(img_index) == 5

    def test_values_are_strings(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        label_map = load_labels(str(tmp_path))
        img_index = build_image_path_index("train", str(tmp_path), label_map)
        for h, p in img_index.items():
            assert isinstance(p, str), f"Expected str path for hash {h}"

    def test_path_ends_with_correct_filename(self, tmp_path: Path) -> None:
        """Image path filename (stem) must equal the app hash."""
        _make_dataset(tmp_path)
        label_map = load_labels(str(tmp_path))
        img_index = build_image_path_index("train", str(tmp_path), label_map)
        for h, p in img_index.items():
            stem = Path(p).stem
            assert stem == h, f"Path stem '{stem}' does not match hash '{h}'"

    def test_missing_png_excluded(self, tmp_path: Path) -> None:
        """Hash with no actual PNG on disk must not appear in the index."""
        _make_dataset(tmp_path)
        label_map = load_labels(str(tmp_path))
        # Remove one image file
        removed_hash = "hash_adware"
        removed_path = tmp_path / "Image" / "train" / "adware" / f"{removed_hash}.png"
        removed_path.unlink()

        img_index = build_image_path_index("train", str(tmp_path), label_map)
        assert removed_hash not in img_index
        assert len(img_index) == 4

    def test_nonexistent_split_dir_returns_empty(self, tmp_path: Path) -> None:
        """Missing Image/<split>/ directory should return empty dict (no crash)."""
        img_index = build_image_path_index("nonexistent_split", str(tmp_path), None)
        assert img_index == {}

    def test_path_is_absolute_or_contains_base_dir(self, tmp_path: Path) -> None:
        """Returned paths should be under the split image directory."""
        _make_dataset(tmp_path)
        label_map = load_labels(str(tmp_path))
        img_index = build_image_path_index("train", str(tmp_path), label_map)
        expected_prefix = str(tmp_path / "Image" / "train")
        for h, p in img_index.items():
            assert p.startswith(expected_prefix), (
                f"Path '{p}' does not start with expected prefix '{expected_prefix}'"
            )


# ---------------------------------------------------------------------------
# get_split_hashes
# ---------------------------------------------------------------------------


class TestGetSplitHashes:
    def test_returns_set(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        hashes = get_split_hashes("train", str(tmp_path))
        assert isinstance(hashes, set)

    def test_returns_correct_hashes(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        hashes = get_split_hashes("train", str(tmp_path))
        expected = {
            "hash_adware", "hash_banking", "hash_benign",
            "hash_riskware", "hash_sms",
        }
        assert hashes == expected

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            get_split_hashes("train", str(tmp_path))

    def test_missing_apk_name_column_raises(self, tmp_path: Path) -> None:
        tab_dir = tmp_path / "Tabular"
        tab_dir.mkdir(parents=True)
        df = pd.DataFrame({"other_col": ["h1", "h2"]})
        df.to_csv(tab_dir / "train-tabular.csv", index=False)
        with pytest.raises(ValueError, match="apk_name"):
            get_split_hashes("train", str(tmp_path))

    def test_count_matches_csv_rows(self, tmp_path: Path) -> None:
        """get_split_hashes should return exactly as many entries as unique apk_name rows."""
        _make_dataset(tmp_path)
        hashes = get_split_hashes("train", str(tmp_path))
        # _make_dataset creates 5 rows with distinct hashes
        assert len(hashes) == 5


# ---------------------------------------------------------------------------
# Cross-loader consistency
# ---------------------------------------------------------------------------


class TestCrossLoaderConsistency:
    def test_tabular_and_sequence_share_all_hashes(self, tmp_path: Path) -> None:
        """In the synthetic dataset every hash appears in both tabular and sequence."""
        _make_dataset(tmp_path)
        tab = load_tabular("train", str(tmp_path))
        seq = load_sequence_index("train", str(tmp_path))
        assert set(tab.keys()) == set(seq.keys())

    def test_image_index_hashes_subset_of_label_map(self, tmp_path: Path) -> None:
        """Every hash in the image index must have a label."""
        _make_dataset(tmp_path)
        label_map = load_labels(str(tmp_path))
        img_index = build_image_path_index("train", str(tmp_path), label_map)
        for h in img_index:
            assert h in label_map, f"Hash '{h}' in image index has no label"

    def test_get_split_hashes_matches_tabular_keys(self, tmp_path: Path) -> None:
        _make_dataset(tmp_path)
        hashes_from_set = get_split_hashes("train", str(tmp_path))
        hashes_from_load = set(load_tabular("train", str(tmp_path)).keys())
        assert hashes_from_set == hashes_from_load
