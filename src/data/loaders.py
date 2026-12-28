"""
Modality loaders for the Multimodal CIC-AndMal2020 dataset.

Three loaders cover the three modalities:
  - Tabular: ``load_tabular`` reads ``Tabular/<split>-tabular.csv``
  - Sequence: ``load_sequence_index`` reads ``Sequence/<split>-sequence.json``
  - Image: ``build_image_path_index`` builds ``{hash: path}`` from the
    ``Image/<split>/<class>/`` directory tree

Helpers:
  - ``load_labels`` reads ``hash_to_class.json`` and returns ``{hash: int}``
  - ``get_split_hashes`` returns the set of hashes in the tabular CSV for a split

All functions are importable and testable without the actual dataset; they only
read from the filesystem when called with a valid ``base_dir``.

Design references:
    - Requirements 1.1, 16.1, 16.2
    - Design: Data Pipeline section and Error Handling table
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Canonical class ordering (matches Config.CLASS_NAMES index 0-based).
# adware=0, banking=1, benign=2, riskware=3, sms=4
CLASS_NAMES: tuple[str, ...] = ("adware", "banking", "benign", "riskware", "sms")
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# Default Kaggle input mount path.
_DEFAULT_BASE_DIR = "/kaggle/input/multimodal-cic-andmal2020"

# The tabular CSV must contain exactly one identifier column; the remaining
# columns are numeric features.
_APK_NAME_COLUMN = "apk_name"
_EXPECTED_FEATURE_COUNT = None  # dynamic: 400 in the current release


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_labels(
    base_dir: str = _DEFAULT_BASE_DIR,
) -> dict[str, int]:
    """Return ``{hash: class_index}`` from ``hash_to_class.json``.

    Class indices follow ``CLASS_NAMES`` order:
    adware=0, banking=1, benign=2, riskware=3, sms=4.

    Parameters
    ----------
    base_dir:
        Root directory of the dataset (Kaggle mount or local extract).

    Returns
    -------
    dict[str, int]
        Mapping from app hash to integer class index.

    Raises
    ------
    FileNotFoundError
        If ``hash_to_class.json`` does not exist under ``base_dir``.
    KeyError
        If a class name in the JSON is not in ``CLASS_NAMES``.
    """
    path = Path(base_dir) / "hash_to_class.json"
    if not path.exists():
        raise FileNotFoundError(
            f"hash_to_class.json not found at '{path}'. "
            "Ensure BASE_DIR points to the dataset root."
        )

    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, str] = json.load(fh)

    label_map: dict[str, int] = {}
    for app_hash, class_name in raw.items():
        if class_name not in CLASS_TO_IDX:
            raise KeyError(
                f"Unknown class '{class_name}' for hash '{app_hash}' in "
                f"'{path}'. Expected one of {CLASS_NAMES}."
            )
        label_map[app_hash] = CLASS_TO_IDX[class_name]

    logger.info("load_labels: loaded %d label entries from '%s'", len(label_map), path)
    return label_map


def load_tabular(
    split: str,
    base_dir: str = _DEFAULT_BASE_DIR,
) -> dict[str, np.ndarray]:
    """Return ``{apk_name: feature_vector}`` from ``Tabular/<split>-tabular.csv``.

    The ``apk_name`` column is used as the hash key and is dropped from the
    feature vector. The remaining feature columns (400 in the current release) are cast to ``float32``; missing
    values are filled with ``0.0``.

    Parameters
    ----------
    split:
        Dataset split name, e.g. ``"train"``, ``"test"``, ``"adv"``, ``"obfus"``.
    base_dir:
        Root directory of the dataset.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from app hash to float32 feature vector (400-dim in the current release).

    Raises
    ------
    FileNotFoundError
        If the CSV file is absent.
    ValueError
        If the CSV is missing the ``apk_name`` column or has no feature columns.
    """
    csv_path = Path(base_dir) / "Tabular" / f"{split}-tabular.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Tabular CSV not found at '{csv_path}'. "
            f"Ensure BASE_DIR is correct and split '{split}' exists."
        )

    df = pd.read_csv(csv_path)

    # Validate identifier column.
    if _APK_NAME_COLUMN not in df.columns:
        raise ValueError(
            f"Required column '{_APK_NAME_COLUMN}' not found in '{csv_path}'. "
            f"Available columns: {list(df.columns)}"
        )

    # Drop the identifier and the trailing 'Class' label column (labels
    # come from hash_to_class.json); keep the static feature columns only.
    drop_cols = [_APK_NAME_COLUMN] + (["Class"] if "Class" in df.columns else [])
    feature_df = df.drop(columns=drop_cols)
    if feature_df.shape[1] == 0:
        raise ValueError(f"No feature columns in '{csv_path}'.")
    n_features = feature_df.shape[1]  # 400 in the current dataset release

    # Fill missing values and convert to float32.
    feature_df = feature_df.fillna(0.0).astype("float32")

    # Build hash → feature vector mapping.
    hashes: list[str] = df[_APK_NAME_COLUMN].astype(str).tolist()
    feature_array: np.ndarray = feature_df.to_numpy(dtype=np.float32)  # (N, n_features)

    tabular_index: dict[str, np.ndarray] = {
        h: feature_array[i] for i, h in enumerate(hashes)
    }

    logger.info(
        "load_tabular: loaded %d rows (%d features) from '%s'",
        len(tabular_index),
        n_features,
        csv_path,
    )
    return tabular_index


def load_sequence_index(
    split: str,
    base_dir: str = _DEFAULT_BASE_DIR,
) -> dict[str, str]:
    """Return ``{hash: api_call_sequence_string}`` from ``Sequence/<split>-sequence.json``.

    The sequence JSON has the structure (verified against the data)::

        {
            "GMLnames": {"0": "hash_a", "1": "hash_b", ...},
            "Label": {"0": "api call sequence for app 0", "1": "...", ...},
            "Class": {"0": "sms", "1": "adware", ...}
        }

    ``GMLnames`` maps integer-string indices to app hashes; the matching
    index in ``Label`` holds that app's API-call sequence string.

    Parameters
    ----------
    split:
        Dataset split name.
    base_dir:
        Root directory of the dataset.

    Returns
    -------
    dict[str, str]
        Mapping from app hash to its API-call sequence string.

    Raises
    ------
    FileNotFoundError
        If the JSON file is absent.
    KeyError
        If the ``GMLnames`` key is missing from the JSON (with file path in
        the error message, per design error-handling table).
    """
    json_path = Path(base_dir) / "Sequence" / f"{split}-sequence.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"Sequence JSON not found at '{json_path}'. "
            f"Ensure BASE_DIR is correct and split '{split}' exists."
        )

    with json_path.open("r", encoding="utf-8") as fh:
        data: dict = json.load(fh)

    if "GMLnames" not in data:
        raise KeyError(
            f"Required key 'GMLnames' not found in '{json_path}'. "
            "Cannot build sequence index without it."
        )

    gml_names: dict[str, str] = data["GMLnames"]  # {"0": "hash", "1": "hash", ...}
    label_dict: dict = data.get("Label", {})

    seq_index: dict[str, str] = {}
    missing_hashes: list[str] = []

    for _idx_str, app_hash in gml_names.items():
        seq = label_dict.get(_idx_str)
        if isinstance(seq, str) and seq.strip():
            seq_index[str(app_hash)] = seq
        else:
            missing_hashes.append(str(app_hash))

    if missing_hashes:
        logger.warning(
            "load_sequence_index: %d hash(es) listed in GMLnames but absent "
            "as top-level keys in '%s'. First 5: %s",
            len(missing_hashes),
            json_path,
            missing_hashes[:5],
        )

    logger.info(
        "load_sequence_index: loaded %d sequence entries from '%s'",
        len(seq_index),
        json_path,
    )
    return seq_index


def build_image_path_index(
    split: str,
    base_dir: str = _DEFAULT_BASE_DIR,
    label_map: Optional[dict[str, int]] = None,
) -> dict[str, str]:
    """Return ``{hash: absolute_image_path}`` for PNGs that exist on disk.

    Images live at ``Image/<split>/<class_name>/<hash>.png``. The class name
    is looked up from ``label_map`` (or derived from scanning subdirectories).

    Parameters
    ----------
    split:
        Dataset split name.
    base_dir:
        Root directory of the dataset.
    label_map:
        ``{hash: class_index}`` mapping returned by ``load_labels``.  When
        provided, only the class subdirectory for each hash is checked, which
        is faster than a full directory scan.  When ``None``, every class
        subdirectory is scanned (slower but requires no pre-loaded label map).

    Returns
    -------
    dict[str, str]
        Mapping from app hash to the absolute path string of its PNG file.
        Only hashes whose image files actually exist are included.
    """
    split_image_dir = Path(base_dir) / "Image" / split
    img_index: dict[str, str] = {}

    if label_map is not None:
        # Fast path: derive class name from label_map, check only that folder.
        idx_to_class: dict[int, str] = {idx: name for name, idx in CLASS_TO_IDX.items()}
        for app_hash, class_idx in label_map.items():
            class_name = idx_to_class.get(class_idx)
            if class_name is None:
                continue
            img_path = split_image_dir / class_name / f"{app_hash}.png"
            if img_path.exists():
                img_index[app_hash] = str(img_path)
    else:
        # Slow path: scan all class subdirectories.
        if not split_image_dir.exists():
            logger.warning(
                "build_image_path_index: image directory '%s' does not exist; "
                "returning empty index.",
                split_image_dir,
            )
            return img_index

        for class_dir in split_image_dir.iterdir():
            if not class_dir.is_dir():
                continue
            for img_file in class_dir.glob("*.png"):
                app_hash = img_file.stem  # filename without .png extension
                img_index[app_hash] = str(img_file)

    logger.info(
        "build_image_path_index: found %d image paths for split '%s'",
        len(img_index),
        split,
    )
    return img_index


def get_split_hashes(
    split: str,
    base_dir: str = _DEFAULT_BASE_DIR,
) -> set[str]:
    """Return the set of app hashes (``apk_name`` values) in the tabular CSV.

    Parameters
    ----------
    split:
        Dataset split name.
    base_dir:
        Root directory of the dataset.

    Returns
    -------
    set[str]
        All hashes listed in ``Tabular/<split>-tabular.csv``.

    Raises
    ------
    FileNotFoundError
        If the CSV file is absent.
    ValueError
        If the CSV is missing the ``apk_name`` column.
    """
    csv_path = Path(base_dir) / "Tabular" / f"{split}-tabular.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Tabular CSV not found at '{csv_path}'."
        )

    df = pd.read_csv(csv_path, usecols=[_APK_NAME_COLUMN])

    if _APK_NAME_COLUMN not in df.columns:
        raise ValueError(
            f"Required column '{_APK_NAME_COLUMN}' not found in '{csv_path}'."
        )

    hashes = set(df[_APK_NAME_COLUMN].astype(str).tolist())
    logger.info(
        "get_split_hashes: found %d hashes in split '%s' from '%s'",
        len(hashes),
        split,
        csv_path,
    )
    return hashes
