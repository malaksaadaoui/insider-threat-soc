"""
Train/validation split utilities and hash-disjointness verification.

Design references:
    - Requirements 7.1, 7.2, 7.3, 9.1, 9.3, 9.4, 6.1, 6.2
    - Design: "Train / Validation Split" and "Hash-Disjointness Verification" sections
"""

from __future__ import annotations

import logging
from collections import defaultdict

import torch
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Train / Validation Split
# ---------------------------------------------------------------------------


def stratified_train_val_split(
    samples: list[dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split samples into train/val stratified by class label.

    Splits by hash (not by row index) so no hash appears in both splits.
    When a hash has multiple rows (e.g. duplicate entries), the hash is
    treated as a single unit whose label is taken from the first occurrence.

    Parameters
    ----------
    samples:
        List of sample dicts, each containing at least ``"hash"`` (str) and
        ``"label"`` (int) keys as produced by ``build_sample_index``.
    val_ratio:
        Fraction of data to place in the validation split. Default ``0.2``.
    seed:
        Random seed for reproducibility. Default ``42``.

    Returns
    -------
    tuple[list[dict], list[dict]]
        ``(train_samples, val_samples)`` — two lists of sample dicts.

    Raises
    ------
    ValueError
        If ``samples`` is empty, ``val_ratio`` is not in ``(0, 1)``, or any
        sample is missing the ``"hash"`` or ``"label"`` key.
    """
    if not samples:
        raise ValueError("samples must not be empty.")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio!r}.")

    # --- group samples by hash (preserve insertion order for the first seen) ---
    hash_to_samples: dict[str, list[dict]] = defaultdict(list)
    hash_to_label: dict[str, int] = {}
    for s in samples:
        try:
            h = s["hash"]
            lbl = s["label"]
        except KeyError as exc:
            raise ValueError(
                f"Each sample must have 'hash' and 'label' keys; "
                f"missing key {exc} in sample: {s!r}"
            ) from exc
        hash_to_samples[h].append(s)
        if h not in hash_to_label:
            hash_to_label[h] = lbl

    all_hashes = list(hash_to_samples.keys())
    all_labels = [hash_to_label[h] for h in all_hashes]

    if len(all_hashes) < 2:
        raise ValueError(
            "Need at least 2 distinct hashes to perform a train/val split."
        )

    # --- stratified split on hashes ---
    train_hashes, val_hashes = train_test_split(
        all_hashes,
        test_size=val_ratio,
        stratify=all_labels,
        random_state=seed,
    )

    train_hash_set = set(train_hashes)
    val_hash_set = set(val_hashes)

    train_samples = [s for h in train_hash_set for s in hash_to_samples[h]]
    val_samples = [s for h in val_hash_set for s in hash_to_samples[h]]

    logger.info(
        "stratified_train_val_split: %d train samples (%d hashes), "
        "%d val samples (%d hashes).",
        len(train_samples),
        len(train_hash_set),
        len(val_samples),
        len(val_hash_set),
    )
    return train_samples, val_samples


# ---------------------------------------------------------------------------
# Hash-Disjointness Verification
# ---------------------------------------------------------------------------


def verify_hash_disjointness(
    train_hashes: set[str],
    *other_splits: tuple[str, set[str]],
) -> dict:
    """Verify no hash appears in both train and any of the other splits.

    Parameters
    ----------
    train_hashes:
        Set of app hashes in the training split.
    *other_splits:
        Any number of ``(split_name, hash_set)`` pairs to check against
        ``train_hashes``.  Typical usage::

            verify_hash_disjointness(
                train_hashes,
                ("adv", adv_hashes),
                ("obfus", obfus_hashes),
            )

    Returns
    -------
    dict
        ``{'disjoint': bool, 'overlaps': {split_name: set_of_hashes}, 'message': str}``

        * ``disjoint`` — ``True`` only if train is disjoint from every
          other split.
        * ``overlaps`` — mapping of split name → set of overlapping hashes;
          empty when ``disjoint`` is ``True``.
        * ``message`` — human-readable summary.  When not disjoint the
          message names which splits overlap and states that robustness
          evaluation is INVALID until the data is re-split by hash.

    Notes
    -----
    This check must run before any robustness evaluation (Requirement 7).
    """
    overlaps: dict[str, set[str]] = {}
    for split_name, split_hashes in other_splits:
        overlap = train_hashes & split_hashes
        if overlap:
            overlaps[split_name] = overlap

    if not overlaps:
        message = (
            "[DISJOINTNESS PASS] train split is hash-disjoint from all "
            + ", ".join(name for name, _ in other_splits)
            + " splits."
        )
        logger.info(message)
        return {"disjoint": True, "overlaps": {}, "message": message}

    # Build a detailed failure message.
    lines = ["[DISJOINTNESS FAIL] The following splits overlap with train:"]
    for split_name, overlap_set in overlaps.items():
        example_hashes = sorted(overlap_set)[:10]
        lines.append(
            f"  train ∩ {split_name}: {len(overlap_set)} hash(es) — "
            f"first 10: {example_hashes}"
        )
    lines.append(
        "Robustness evaluation is INVALID for the overlapping splits "
        "until the data is re-split by hash."
    )
    message = "\n".join(lines)
    logger.warning(message)
    return {"disjoint": False, "overlaps": overlaps, "message": message}


# ---------------------------------------------------------------------------
# Class Weights
# ---------------------------------------------------------------------------


def compute_class_weights(
    samples: list[dict],
    num_classes: int,
) -> torch.Tensor:
    """Compute inverse-frequency class weights from a list of samples.

    Each sample is a dict with a ``"label"`` key (int in ``[0, num_classes)``).
    Returns a ``FloatTensor`` of shape ``[num_classes]`` normalized so that
    the weights sum to ``num_classes`` (i.e. mean weight == 1.0).

    Minority classes receive higher weights than majority classes.

    Parameters
    ----------
    samples:
        List of sample dicts, each with a ``"label"`` key.
    num_classes:
        Total number of classes.

    Returns
    -------
    torch.Tensor
        FloatTensor of shape ``[num_classes]`` with weights summing to
        ``num_classes``.

    Raises
    ------
    ValueError
        If ``samples`` is empty or any label is outside ``[0, num_classes)``.
    """
    if not samples:
        raise ValueError("samples must not be empty.")

    counts = torch.zeros(num_classes, dtype=torch.float32)
    for s in samples:
        lbl = s["label"]
        if not (0 <= lbl < num_classes):
            raise ValueError(
                f"Label {lbl!r} is out of range [0, {num_classes}). "
                f"Check the sample: {s!r}"
            )
        counts[lbl] += 1.0

    # Replace zero counts with 1 to avoid division by zero (unseen classes
    # get the same weight as a class with 1 sample, which is conservative).
    zero_mask = counts == 0.0
    counts[zero_mask] = 1.0

    # Inverse-frequency weights: w_c = 1 / count_c
    weights = 1.0 / counts

    # Normalize so weights sum to num_classes (mean == 1).
    weights = weights * (num_classes / weights.sum())

    logger.info(
        "compute_class_weights: class counts %s → weights %s",
        counts.tolist(),
        weights.tolist(),
    )
    return weights
