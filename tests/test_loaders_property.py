"""
Property-based tests for src/data/loaders.py.

Uses Hypothesis for data generation; actual file I/O is performed against
temporary directories (pytest's tmp_path fixture) so the real Kaggle dataset
is never required.

Properties tested
-----------------
P1  Tabular feature vector length
    For any valid tabular CSV with exactly N numeric columns beyond the hash
    column, load_tabular returns vectors of exactly N dimensions.

P2  Label map completeness
    For any hash_to_class.json whose class names are all valid, every hash in
    the file appears as a key in the returned label map.

P3  Sequence index hash coverage
    For any sequence JSON with M entries in GMLnames, the returned index
    contains at most M entries (some may be missing as top-level keys).

P4  No NaN in tabular output
    For any tabular CSV that contains missing values, load_tabular returns
    vectors with no NaN values (missing cells are filled with 0.0).

**Validates: Requirements 1.1, 16.1, 16.2**
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

# Ensure src/ is on the path when running from the project root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.loaders import (
    CLASS_NAMES,
    load_labels,
    load_sequence_index,
    load_tabular,
)

# ---------------------------------------------------------------------------
# Shared Hypothesis strategies
# ---------------------------------------------------------------------------

# Valid class names as defined in src/data/loaders.py
_VALID_CLASS_NAMES: list[str] = list(CLASS_NAMES)  # adware, banking, benign, riskware, sms

# Strategy that generates a single valid app hash string (non-empty hex-like).
_hash_strategy = st.text(
    alphabet="abcdef0123456789",
    min_size=4,
    max_size=32,
).filter(lambda s: len(s.strip()) > 0)

# Strategy that picks a valid class name.
_class_name_strategy = st.sampled_from(_VALID_CLASS_NAMES)


# ---------------------------------------------------------------------------
# P1 — Tabular feature vector length
# ---------------------------------------------------------------------------

@given(
    n_features=st.integers(min_value=1, max_value=200),
    n_rows=st.integers(min_value=1, max_value=50),
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_p1_tabular_feature_vector_length(
    n_features: int,
    n_rows: int,
) -> None:
    """
    **P1 — Tabular feature vector length**

    For any valid tabular CSV with exactly N numeric columns beyond the hash
    column, load_tabular returns vectors of exactly N dimensions.

    **Validates: Requirements 1.1**
    """
    # Build a minimal valid CSV with n_rows rows and n_features feature columns.
    # We write to a real temp directory because load_tabular reads from the
    # filesystem; tmp_path cannot be passed through @given so we use tempfile.
    with tempfile.TemporaryDirectory() as base_dir_str:
        base_dir = Path(base_dir_str)
        tab_dir = base_dir / "Tabular"
        tab_dir.mkdir(parents=True)

        feature_cols = [f"feat_{i}" for i in range(n_features)]
        hashes = [f"hash{i:04d}" for i in range(n_rows)]

        rows: list[dict[str, Any]] = []
        for h in hashes:
            row: dict[str, Any] = {"apk_name": h}
            row.update({col: 1.0 for col in feature_cols})
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(tab_dir / "train-tabular.csv", index=False)

        # Monkey-patch the expected feature count so the loader accepts N != 79.
        import data.loaders as loaders_module
        original = loaders_module._EXPECTED_FEATURE_COUNT
        try:
            loaders_module._EXPECTED_FEATURE_COUNT = n_features
            result = load_tabular("train", base_dir_str)
        finally:
            loaders_module._EXPECTED_FEATURE_COUNT = original

        # Every returned vector must have exactly n_features dimensions.
        assert len(result) == n_rows, (
            f"Expected {n_rows} entries, got {len(result)}"
        )
        for h, vec in result.items():
            assert isinstance(vec, np.ndarray), (
                f"Vector for {h} is {type(vec)}, expected np.ndarray"
            )
            assert vec.shape == (n_features,), (
                f"Vector shape {vec.shape} != ({n_features},) for hash {h}"
            )


# ---------------------------------------------------------------------------
# P2 — Label map completeness
# ---------------------------------------------------------------------------

@given(
    hash_class_pairs=st.lists(
        st.tuples(_hash_strategy, _class_name_strategy),
        min_size=1,
        max_size=100,
    )
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_p2_label_map_completeness(
    hash_class_pairs: list[tuple[str, str]],
) -> None:
    """
    **P2 — Label map completeness**

    For any hash_to_class.json whose class names are all valid, every hash in
    the file appears as a key in the returned label map.

    **Validates: Requirements 1.1, 16.1**
    """
    # Deduplicate: later entries for the same hash overwrite earlier ones
    # (mimicking dict construction), so ground truth is the last value per hash.
    hash_to_class: dict[str, str] = {}
    for h, cls in hash_class_pairs:
        hash_to_class[h] = cls

    with tempfile.TemporaryDirectory() as base_dir_str:
        base_dir = Path(base_dir_str)
        (base_dir / "hash_to_class.json").write_text(
            json.dumps(hash_to_class), encoding="utf-8"
        )

        label_map = load_labels(base_dir_str)

        # Every hash written to the file must appear in the returned map.
        for h in hash_to_class:
            assert h in label_map, (
                f"Hash '{h}' present in hash_to_class.json but absent from label_map"
            )

        # The returned map must not contain extra hashes.
        assert len(label_map) == len(hash_to_class), (
            f"label_map has {len(label_map)} entries but hash_to_class has "
            f"{len(hash_to_class)} unique hashes"
        )


# ---------------------------------------------------------------------------
# P3 — Sequence index hash coverage
# ---------------------------------------------------------------------------

@given(
    gml_entries=st.lists(
        st.tuples(
            _hash_strategy,                # app hash
            st.booleans(),                 # True → include as top-level key
        ),
        min_size=1,
        max_size=100,
    )
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_p3_sequence_index_hash_coverage(
    gml_entries: list[tuple[str, bool]],
) -> None:
    """
    **P3 — Sequence index hash coverage**

    For any sequence JSON with M unique entries in GMLnames, the returned
    index contains at most M entries — it never fabricates hashes beyond
    those registered in GMLnames.

    **Validates: Requirements 1.1, 16.2**
    """
    # Build the GMLnames mapping (deduplicated hashes keep the last bool).
    unique_hashes: dict[str, bool] = {}
    for h, present in gml_entries:
        unique_hashes[h] = present  # last value wins for duplicates

    gml_names: dict[str, str] = {
        str(i): h for i, h in enumerate(unique_hashes.keys())
    }
    m = len(gml_names)  # number of unique hashes in GMLnames

    # Build the full sequence JSON: GMLnames + optionally per-hash string.
    seq_data: dict[str, Any] = {"GMLnames": gml_names}
    for h, present in unique_hashes.items():
        if present:
            seq_data[h] = f"android.api.call.for.{h}"

    with tempfile.TemporaryDirectory() as base_dir_str:
        base_dir = Path(base_dir_str)
        seq_dir = base_dir / "Sequence"
        seq_dir.mkdir(parents=True)
        (seq_dir / "train-sequence.json").write_text(
            json.dumps(seq_data), encoding="utf-8"
        )

        seq_index = load_sequence_index("train", base_dir_str)

        # The index must never exceed M entries.
        assert len(seq_index) <= m, (
            f"seq_index has {len(seq_index)} entries but GMLnames only has {m}"
        )

        # Every key in seq_index must be a hash that was listed in GMLnames.
        gml_hash_set = set(gml_names.values())
        for h in seq_index:
            assert h in gml_hash_set, (
                f"seq_index contains hash '{h}' that was not in GMLnames"
            )

        # Hashes that were given a top-level key MUST appear in the index.
        for h, present in unique_hashes.items():
            if present:
                assert h in seq_index, (
                    f"Hash '{h}' was listed in GMLnames and has a top-level key "
                    "but is absent from seq_index"
                )


# ---------------------------------------------------------------------------
# P4 — No NaN in tabular output
# ---------------------------------------------------------------------------

@given(
    n_rows=st.integers(min_value=1, max_value=30),
    nan_fraction=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_p4_no_nan_in_tabular_output(
    n_rows: int,
    nan_fraction: float,
) -> None:
    """
    **P4 — No NaN in tabular output**

    For any tabular CSV whose cells may contain NaN / missing values,
    load_tabular fills every missing cell with 0.0, so the returned vectors
    contain no NaN values regardless of how many cells were originally missing.

    **Validates: Requirements 1.1**
    """
    n_features = 79  # fixed to what the real loader expects

    with tempfile.TemporaryDirectory() as base_dir_str:
        base_dir = Path(base_dir_str)
        tab_dir = base_dir / "Tabular"
        tab_dir.mkdir(parents=True)

        feature_cols = [f"feat_{i}" for i in range(n_features)]
        hashes = [f"hash{i:04d}" for i in range(n_rows)]

        rng = np.random.default_rng(seed=42)
        rows: list[dict[str, Any]] = []
        for h in hashes:
            row: dict[str, Any] = {"apk_name": h}
            for col in feature_cols:
                # Randomly make some cells NaN according to nan_fraction.
                if rng.random() < nan_fraction:
                    row[col] = float("nan")
                else:
                    row[col] = rng.uniform(-10.0, 10.0)
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(tab_dir / "train-tabular.csv", index=False)

        result = load_tabular("train", base_dir_str)

        # No vector in the result may contain a NaN value.
        for h, vec in result.items():
            assert not np.any(np.isnan(vec)), (
                f"Vector for hash '{h}' contains NaN after load_tabular "
                f"(nan_fraction={nan_fraction:.3f})"
            )
