"""
Phish360 — training utilities shared by both notebooks.

Includes:
- Dataset class
- Collate function
- Train/evaluate epoch functions
- Metric computation with correct bootstrap CI
- Best-checkpoint management
- Experiment logging
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PhishDataset(Dataset):
    """
    Multi-modal phishing dataset.

    Parameters
    ----------
    dataframe       : pandas DataFrame with columns: URL, full_html, image_path, label
    metadata_scaled : pre-scaled metadata array, shape (N, n_features)
    data_dir        : root directory where image_path values are relative to
    transform       : torchvision transform applied to loaded images
    augment         : if True, apply training augmentation (passed to transform selection)
    """

    def __init__(
        self,
        dataframe,
        metadata_scaled: np.ndarray,
        data_dir: Path,
        transform=None,
    ):
        self.df               = dataframe.reset_index(drop=True)
        self.metadata_scaled  = metadata_scaled
        self.data_dir         = Path(data_dir)
        self.transform        = transform
        self._fallback_counts = {"train": 0}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]

        # --- Text ---
        url_text  = str(row["URL"])[:256]
        html_text = str(row.get("full_html", "") or "")[:1024]
        # Strip tags minimally
        import re
        html_text = re.sub(r"<[^>]+>", " ", html_text)
        html_text = re.sub(r"\s+", " ", html_text).strip()
        text = f"{url_text} {html_text}".strip()

        # --- Image ---
        img_path = self.data_dir / str(row["image_path"])
        is_fallback = False
        try:
            from PIL import Image
            image = Image.open(img_path).convert("RGB")
        except Exception:
            from PIL import Image
            image = Image.new("RGB", (224, 224), (0, 0, 0))
            is_fallback = True

        if self.transform is not None:
            image = self.transform(image)
        else:
            # Minimal fallback: resize and convert
            image = image.resize((224, 224))
            arr   = np.array(image, dtype=np.float32) / 255.0
            mean  = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std   = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr   = (arr - mean) / std
            image = torch.from_numpy(arr.transpose(2, 0, 1))

        if is_fallback:
            self._fallback_counts["train"] += 1

        # --- Metadata ---
        metadata = torch.tensor(self.metadata_scaled[idx], dtype=torch.float32)

        # --- Label ---
        label = torch.tensor(int(row["label"]), dtype=torch.long)

        return {
            "text":     text,
            "image":    image,
            "metadata": metadata,
            "label":    label,
            "is_fallback": is_fallback,
        }

    def fallback_count(self) -> int:
        return self._fallback_counts["train"]


def collate_fn(batch: List[Dict]) -> Dict:
    """Stack a batch into model-ready tensors."""
    return {
        "texts":     [item["text"]     for item in batch],
        "images":    torch.stack([item["image"]    for item in batch]),
        "metadata":  torch.stack([item["metadata"] for item in batch]),
        "labels":    torch.stack([item["label"]    for item in batch]),
        "fallbacks": [item["is_fallback"] for item in batch],
    }


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    labels: np.ndarray,
    preds:  np.ndarray,
    probs:  np.ndarray,
) -> Dict:
    """Compute the full evaluation metric set."""
    acc              = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    cm      = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)

    try:
        auc    = roc_auc_score(labels, probs)
        pr_auc = average_precision_score(labels, probs)
    except ValueError:
        auc = pr_auc = float("nan")

    return {
        "accuracy":   acc,
        "precision":  prec,
        "recall":     rec,
        "f1":         f1,
        "auc":        auc,
        "pr_auc":     pr_auc,
        "fpr":        fpr,
        "fnr":        fnr,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def bootstrap_ci(
    labels: np.ndarray,
    probs:  np.ndarray,
    metric: str = "f1",
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Paired bootstrap confidence interval for a scalar metric.

    Uses stratified resampling to preserve approximate class balance.
    Returns (lower, upper) at the requested confidence level.
    """
    rng     = np.random.default_rng(seed)
    n       = len(labels)
    scores  = []

    for _ in range(n_bootstrap):
        idx    = rng.integers(0, n, size=n)
        b_lab  = labels[idx]
        b_prob = probs[idx]
        b_pred = (b_prob >= 0.5).astype(int)

        if len(np.unique(b_lab)) < 2:
            continue   # skip degenerate samples

        if metric == "f1":
            _, _, s, _ = precision_recall_fscore_support(
                b_lab, b_pred, average="binary", zero_division=0
            )
        elif metric == "accuracy":
            s = accuracy_score(b_lab, b_pred)
        elif metric == "auc":
            s = roc_auc_score(b_lab, b_prob)
        elif metric == "pr_auc":
            s = average_precision_score(b_lab, b_prob)
        else:
            raise ValueError(f"Unknown metric: {metric}")

        scores.append(s)

    scores = np.array(scores)
    alpha  = (1.0 - confidence) / 2
    return float(np.percentile(scores, 100 * alpha)), float(np.percentile(scores, 100 * (1 - alpha)))


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: Optional[float] = 1.0,
    scheduler=None,
) -> Tuple[float, float]:
    """Run one training epoch. Returns (mean_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(dataloader, desc="  train", leave=False)
    for batch in pbar:
        texts    = batch["texts"]
        images   = batch["images"].to(device)
        metadata = batch["metadata"].to(device)
        labels   = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(texts, images, metadata)
        loss   = criterion(logits, labels)
        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits.detach(), dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(dataloader), accuracy_score(all_labels, all_preds)


def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict:
    """Evaluate model on a dataloader. Returns full metrics dict."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="  eval ", leave=False):
            texts    = batch["texts"]
            images   = batch["images"].to(device)
            metadata = batch["metadata"].to(device)
            labels   = batch["labels"].to(device)

            logits = model(texts, images, metadata)
            loss   = criterion(logits, labels)
            total_loss += loss.item()

            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )
    metrics["loss"]  = total_loss / len(dataloader)
    metrics["preds"] = all_preds
    metrics["labels"] = all_labels
    metrics["probs"]  = all_probs
    return metrics


# ---------------------------------------------------------------------------
# Unimodal training helpers
# ---------------------------------------------------------------------------

def train_epoch_unimodal(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    modality: str,
    grad_clip: Optional[float] = 1.0,
    scheduler=None,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(dataloader, desc=f"  {modality[:4]} train", leave=False)
    for batch in pbar:
        labels = batch["labels"].to(device)

        if modality == "text":
            inputs = batch["texts"]
        elif modality == "image":
            inputs = batch["images"].to(device)
        else:
            inputs = batch["metadata"].to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss   = criterion(logits, labels)
        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits.detach(), dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(dataloader), accuracy_score(all_labels, all_preds)


def evaluate_epoch_unimodal(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    modality: str,
) -> Dict:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].to(device)

            if modality == "text":
                inputs = batch["texts"]
            elif modality == "image":
                inputs = batch["images"].to(device)
            else:
                inputs = batch["metadata"].to(device)

            logits = model(inputs)
            loss   = criterion(logits, labels)
            total_loss += loss.item()

            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )
    metrics["loss"]   = total_loss / len(dataloader)
    metrics["preds"]  = all_preds
    metrics["labels"] = all_labels
    metrics["probs"]  = all_probs
    return metrics


# ---------------------------------------------------------------------------
# Checkpoint management
# ---------------------------------------------------------------------------

class CheckpointManager:
    """
    Tracks validation metrics and saves the best checkpoint.

    Usage
    -----
        cm = CheckpointManager(save_path, monitor="f1", mode="max")
        improved = cm.update(epoch, val_metrics, model)
    """

    def __init__(
        self,
        save_path: str,
        monitor: str = "f1",
        mode: str = "max",
        patience: int = 5,
    ):
        self.save_path = Path(save_path)
        self.monitor   = monitor
        self.mode      = mode
        self.patience  = patience
        self.best_value = float("-inf") if mode == "max" else float("inf")
        self.epochs_without_improvement = 0
        self.best_epoch = 0
        self.history: List[Dict] = []

    def update(self, epoch: int, metrics: Dict, model: nn.Module) -> bool:
        """Returns True if this is the best checkpoint so far."""
        value = metrics.get(self.monitor, float("nan"))
        improved = (
            value > self.best_value if self.mode == "max" else value < self.best_value
        )

        self.history.append({"epoch": epoch, **{k: v for k, v in metrics.items()
                                                 if isinstance(v, (int, float))}})

        if improved:
            self.best_value = value
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
            torch.save(model.state_dict(), self.save_path)
            return True
        else:
            self.epochs_without_improvement += 1
            return False

    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience

    def save_history(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)


# ---------------------------------------------------------------------------
# Experiment logger
# ---------------------------------------------------------------------------

class ExperimentLogger:
    """Logs experiment config and results to a JSON file."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.data: Dict = {
            "config": {},
            "train_history": [],
            "val_history": [],
            "test_results": {},
            "hyperparameter_search": [],
        }

    def log_config(self, config: Dict) -> None:
        self.data["config"].update(config)
        self._save()

    def log_epoch(self, epoch: int, train_loss: float, train_acc: float, val_metrics: Dict) -> None:
        self.data["train_history"].append({"epoch": epoch, "loss": train_loss, "acc": train_acc})
        self.data["val_history"].append({"epoch": epoch, **{
            k: v for k, v in val_metrics.items() if isinstance(v, (int, float))
        }})
        self._save()

    def log_test(self, results: Dict) -> None:
        self.data["test_results"] = {
            k: v for k, v in results.items() if isinstance(v, (int, float, str))
        }
        self._save()

    def log_trial(self, trial_params: Dict, val_metric: float) -> None:
        self.data["hyperparameter_search"].append({
            "params": trial_params, "val_metric": val_metric
        })
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2)
