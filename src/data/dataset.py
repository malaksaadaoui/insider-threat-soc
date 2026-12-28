"""
MultiModal Dataset for the Multimodal CIC-AndMal2020 dataset.

Provides:
  - ``build_sample_index``: hash-joins all three modalities for a split,
    attaches per-modality Availability Flags, and pairs each sample with its
    class label.  Hashes absent from ``hash_to_class.json`` are skipped with a
    warning.  Hashes present in at least one modality but absent from one or
    more modalities are **kept** (missing modalities flagged, not dropped).

  - ``MultiModalDataset``: a ``torch.utils.data.Dataset`` that wraps the sample
    index produced by ``build_sample_index``.  ``__getitem__`` streams images
    per-batch (not pre-loaded), tokenises sequences using the provided
    vocabulary, and optionally applies modality dropout during training.

Design references:
    - Requirements 1.2, 1.3, 1.4, 1.5, 4.2, 16.3
    - Design: Data Pipeline, Availability Flag, MultiModal Dataset data model
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
import torchvision.transforms as T

from src.config import Config
from src.data.loaders import (
    build_image_path_index,
    load_labels,
    load_sequence_index,
    load_tabular,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Image transforms
# ---------------------------------------------------------------------------

# Shared normalisation constants (ImageNet mean/std) for the pretrained backbone.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

_EVAL_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])

_TRAIN_TRANSFORM = T.Compose([
    T.Resize((224, 224)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=5),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])

# Zero image tensor returned for missing images.
_ZERO_IMAGE = torch.zeros(3, 224, 224, dtype=torch.float32)


# ---------------------------------------------------------------------------
# build_sample_index
# ---------------------------------------------------------------------------


def build_sample_index(
    split: str,
    cfg: Config,
) -> list[dict]:
    """Join all three modalities for a split by app hash.

    Returns a list of sample dicts, one per unique app hash found in
    *at least one* modality **and** present in ``hash_to_class.json``.
    Missing modalities are flagged via Availability Flags, not dropped.

    Each dict contains:

    .. code-block:: python

        {
            "hash":               str,           # app hash (join key)
            "label":              int,           # class index 0-4
            "tabular":            np.ndarray | None,  # shape (n_features,) float32 or None
            "image_path":         str | None,    # absolute path to PNG or None
            "sequence":           str | None,    # API-call string or None
            "tabular_available":  bool,
            "image_available":    bool,
            "sequence_available": bool,
        }

    Parameters
    ----------
    split:
        Dataset split name, e.g. ``"train"``, ``"test"``, ``"adv"``, ``"obfus"``.
    cfg:
        :class:`~src.config.Config` instance (provides ``BASE_DIR``).

    Returns
    -------
    list[dict]
        One dict per joined sample.
    """
    base_dir = cfg.BASE_DIR

    # 1. Load the label map (required; raises FileNotFoundError if absent).
    label_map: dict[str, int] = load_labels(base_dir)

    # 2. Load each modality index (loaders raise on hard failures like missing
    #    required columns/keys; they return empty dicts when files are absent
    #    or when hashes simply lack an entry).
    try:
        tab_index: dict[str, np.ndarray] = load_tabular(split, base_dir)
    except FileNotFoundError:
        logger.warning(
            "build_sample_index: tabular CSV not found for split '%s'; "
            "all samples will have tabular_available=False.",
            split,
        )
        tab_index = {}

    try:
        seq_index: dict[str, str] = load_sequence_index(split, base_dir)
    except (FileNotFoundError, KeyError):
        logger.warning(
            "build_sample_index: sequence JSON not found or malformed for split '%s'; "
            "all samples will have sequence_available=False.",
            split,
        )
        seq_index = {}

    img_index: dict[str, str] = build_image_path_index(split, base_dir, label_map)

    # 3. Union of all hashes seen across any modality.
    all_hashes: set[str] = set(tab_index) | set(img_index) | set(seq_index)

    # 4. Build sample list; skip hashes with no label entry.
    samples: list[dict] = []
    skipped = 0

    for h in all_hashes:
        if h not in label_map:
            logger.warning(
                "build_sample_index: hash '%s' not found in hash_to_class.json; "
                "skipping.",
                h,
            )
            skipped += 1
            continue

        tab_avail = h in tab_index
        img_avail = h in img_index
        seq_avail = h in seq_index

        samples.append({
            "hash": h,
            "label": label_map[h],
            "tabular": tab_index[h] if tab_avail else None,
            "image_path": img_index[h] if img_avail else None,
            "sequence": seq_index[h] if seq_avail else None,
            "tabular_available": tab_avail,
            "image_available": img_avail,
            "sequence_available": seq_avail,
        })

    if skipped:
        logger.warning(
            "build_sample_index: skipped %d hash(es) absent from hash_to_class.json.",
            skipped,
        )

    logger.info(
        "build_sample_index: split='%s', %d samples "
        "(tab=%d, img=%d, seq=%d available).",
        split,
        len(samples),
        sum(1 for s in samples if s["tabular_available"]),
        sum(1 for s in samples if s["image_available"]),
        sum(1 for s in samples if s["sequence_available"]),
    )
    return samples


# ---------------------------------------------------------------------------
# MultiModalDataset
# ---------------------------------------------------------------------------


class MultiModalDataset(Dataset):
    """PyTorch Dataset for the multimodal Android malware dataset.

    - Tabular features are returned as ``float32`` tensors of shape ``[feat_dim]``
      (zeros when unavailable).
    - Images are loaded on-the-fly inside ``__getitem__`` via PIL (per-batch
      streaming; never pre-loaded into memory).  Missing images → zero tensor
      ``[3, 224, 224]``.
    - Sequences are tokenised using the supplied ``vocab`` dict; OOV tokens map
      to ``vocab['<UNK>']``; output is padded/truncated to
      ``cfg.MAX_SEQ_LEN``.  Missing sequences → zero tensor ``[MAX_SEQ_LEN]``.
    - During training (``training=True``) modality dropout randomly zeroes a
      modality tensor *and* sets its availability flag to ``False`` with
      probability ``cfg.MODALITY_DROPOUT_PROB`` per modality.

    Parameters
    ----------
    samples:
        List of sample dicts from :func:`build_sample_index`.
    vocab:
        ``dict[str, int]`` mapping token → integer ID.  Must contain the
        special key ``'<UNK>'``.
    cfg:
        :class:`~src.config.Config` instance.
    training:
        When ``True``, enables training augmentation (image transforms +
        modality dropout).
    """

    def __init__(
        self,
        samples: list[dict],
        vocab: dict[str, int],
        cfg: Config,
        training: bool = False,
        feat_dim: int = 400,
    ) -> None:
        self._samples = samples
        self._vocab = vocab
        self._cfg = cfg
        self._training = training
        self._feat_dim = feat_dim
        self._unk_id: int = vocab.get("<UNK>", 1)
        self._pad_id: int = vocab.get("<PAD>", 0)
        self._transform = _TRAIN_TRANSFORM if training else _EVAL_TRANSFORM

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> dict:
        """Return a tensor dict for sample at position ``idx``.

        Returns
        -------
        dict with keys:
            ``tabular``          : FloatTensor[feat_dim]
            ``image``            : FloatTensor[3, 224, 224]
            ``sequence``         : LongTensor[MAX_SEQ_LEN]
            ``label``            : LongTensor scalar
            ``tabular_available``: BoolTensor scalar
            ``image_available``  : BoolTensor scalar
            ``sequence_available``: BoolTensor scalar
        """
        sample = self._samples[idx]

        # ---- Tabular -------------------------------------------------------
        tab_avail: bool = sample["tabular_available"]
        if tab_avail:
            tabular: torch.Tensor = torch.from_numpy(
                sample["tabular"].copy()
            ).float()
        else:
            tabular = torch.zeros(self._feat_dim, dtype=torch.float32)

        # ---- Image ---------------------------------------------------------
        img_avail: bool = sample["image_available"]
        if img_avail:
            img_tensor = self._load_image(sample["image_path"])
            # If loading failed (corrupt file etc.), treat as unavailable.
            if img_tensor is None:
                img_tensor = _ZERO_IMAGE.clone()
                img_avail = False
        else:
            img_tensor = _ZERO_IMAGE.clone()

        # ---- Sequence ------------------------------------------------------
        seq_avail: bool = sample["sequence_available"]
        if seq_avail:
            seq_tensor = self._encode_sequence(sample["sequence"])
        else:
            seq_tensor = torch.zeros(self._cfg.MAX_SEQ_LEN, dtype=torch.long)

        # ---- Modality dropout (training only) ------------------------------
        if self._training:
            tabular, tab_avail = self._maybe_drop(tabular, tab_avail)
            img_tensor, img_avail = self._maybe_drop(img_tensor, img_avail)
            seq_tensor, seq_avail = self._maybe_drop(seq_tensor, seq_avail)

        return {
            "tabular": tabular,
            "image": img_tensor,
            "sequence": seq_tensor,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "tabular_available": torch.tensor(tab_avail, dtype=torch.bool),
            "image_available": torch.tensor(img_avail, dtype=torch.bool),
            "sequence_available": torch.tensor(seq_avail, dtype=torch.bool),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_image(self, path: str) -> Optional[torch.Tensor]:
        """Load, convert to RGB, and apply the transform to a PNG at ``path``.

        Returns ``None`` if the file cannot be opened (corrupt, truncated,
        or zero-byte placeholder).
        """
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                return self._transform(img)
        except (OSError, UnidentifiedImageError, Exception) as exc:
            logger.warning(
                "MultiModalDataset: could not load image '%s' (%s); "
                "returning zero tensor.",
                path,
                exc,
            )
            return None

    def _encode_sequence(self, text: str) -> torch.LongTensor:
        """Tokenise ``text`` and return a padded/truncated LongTensor.

        Tokens are split on whitespace.  OOV tokens map to ``<UNK>``.  The
        output length is exactly ``cfg.MAX_SEQ_LEN`` (padded with ``<PAD>``
        or truncated if longer).
        """
        max_len = self._cfg.MAX_SEQ_LEN
        tokens = text.split()
        ids = [self._vocab.get(tok, self._unk_id) for tok in tokens]

        # Truncate
        ids = ids[:max_len]
        # Pad
        ids += [self._pad_id] * (max_len - len(ids))

        return torch.tensor(ids, dtype=torch.long)

    def _maybe_drop(
        self,
        tensor: torch.Tensor,
        available: bool,
    ) -> tuple[torch.Tensor, bool]:
        """Apply modality dropout: zero the tensor and set available=False."""
        if available and random.random() < self._cfg.MODALITY_DROPOUT_PROB:
            return torch.zeros_like(tensor), False
        return tensor, available
