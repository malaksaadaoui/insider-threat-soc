"""
Training loop, optimizer builder, and checkpoint logic for MAMC.

Public API
----------
build_optimizer      — AdamW with differential LRs (backbone vs head).
save_checkpoint      — Persist model, optimizer, epoch, and val_macro_f1.
load_checkpoint      — Restore from a checkpoint file.
train_one_epoch      — Single-epoch training with AMP + gradient accumulation.
evaluate             — Validation inference; returns macro-F1, per-class F1,
                       and confusion matrix.
train                — Full training loop with LR scheduling and checkpointing.
TrainResult          — Dataclass that summarises the completed training run.
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, confusion_matrix

from src.config import Config
from src.training.losses import CombinedLoss


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    """Summary of a completed training run."""
    best_val_macro_f1: float
    best_epoch: int
    train_losses: list[float] = field(default_factory=list)
    val_macro_f1s: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    """
    Build AdamW with differential learning rates.

    Parameters named ``'backbone'`` (or inside a submodule literally named
    ``backbone``) receive ``cfg.LR_BACKBONE``; every other parameter receives
    ``cfg.LR_HEAD``.  ``cfg.WEIGHT_DECAY`` is applied to both groups.

    Parameters
    ----------
    model:  Any ``nn.Module`` with optional ``backbone`` submodule.
    cfg:    Configuration dataclass.

    Returns
    -------
    ``torch.optim.AdamW`` instance.
    """
    backbone_ids: set[int] = set()

    # Collect parameter IDs that belong to any submodule named "backbone".
    for name, module in model.named_modules():
        # Match the module itself when its last name component is "backbone",
        # or any child module of one named "backbone".
        parts = name.split(".")
        if "backbone" in parts:
            for p in module.parameters():
                backbone_ids.add(id(p))

    # Also catch top-level parameters whose *name* contains "backbone".
    for name, p in model.named_parameters():
        if "backbone" in name:
            backbone_ids.add(id(p))

    backbone_params = [p for p in model.parameters() if id(p) in backbone_ids]
    head_params     = [p for p in model.parameters() if id(p) not in backbone_ids]

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": cfg.LR_BACKBONE})
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.LR_HEAD})

    # Fallback: single group if neither list was populated.
    if not param_groups:
        param_groups = [{"params": list(model.parameters()), "lr": cfg.LR_HEAD}]

    return torch.optim.AdamW(param_groups, weight_decay=cfg.WEIGHT_DECAY)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_macro_f1: float,
    path: str,
    scheduler: Optional[object] = None,
    cfg: Optional[Config] = None,
) -> None:
    """
    Persist training state to *path*.

    The checkpoint dict contains:
    ``epoch``, ``model_state``, ``optimizer_state``, ``val_macro_f1``,
    and optionally ``scheduler_state`` and ``config``.

    Parameters
    ----------
    model:        The model whose ``state_dict`` will be saved.
    optimizer:    The optimizer whose ``state_dict`` will be saved.
    epoch:        Last completed epoch index (0-indexed).
    val_macro_f1: Validation macro-F1 at this epoch.
    path:         Destination file path.
    scheduler:    Optional LR scheduler; its ``state_dict`` is saved when given.
    cfg:          Optional ``Config`` instance; serialized via ``to_json``.
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    ckpt: dict = {
        "epoch":           epoch,
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "val_macro_f1":    val_macro_f1,
    }
    if scheduler is not None:
        ckpt["scheduler_state"] = scheduler.state_dict()
    if cfg is not None:
        ckpt["config"] = cfg.to_json()
    torch.save(ckpt, path)


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: str,
    scheduler: Optional[object] = None,
) -> dict:
    """
    Load a checkpoint saved by :func:`save_checkpoint`.

    Applies ``model_state`` and ``optimizer_state`` in-place.  Returns a
    dict with at least ``"epoch"`` and ``"val_macro_f1"`` keys.

    If the file is corrupt or incompatible, logs the error and returns
    ``{"epoch": 0, "val_macro_f1": 0.0}`` so training can restart cleanly.

    Parameters
    ----------
    model:     Target model (state dict loaded in-place).
    optimizer: Target optimizer (state dict loaded in-place).
    path:      Path to the checkpoint file.
    scheduler: Optional scheduler; its state dict is restored when present.

    Returns
    -------
    dict  with keys ``'epoch'`` and ``'val_macro_f1'`` (and others from the
    checkpoint).
    """
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if scheduler is not None and "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        return ckpt
    except (RuntimeError, KeyError, Exception) as exc:
        print(f"[checkpoint] Failed to load '{path}': {exc}. Starting from epoch 0.")
        return {"epoch": 0, "val_macro_f1": 0.0}


# ---------------------------------------------------------------------------
# Single-epoch training
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: CombinedLoss,
    device: torch.device,
    scaler,                        # torch.cuda.amp.GradScaler
    accum_steps: int = 1,
) -> float:
    """
    Train the model for one full pass over *loader*.

    Supports mixed precision (via *scaler*) and gradient accumulation
    (``accum_steps > 1``).  Catches ``torch.cuda.OutOfMemoryError`` and
    re-raises it with a helpful message.

    The model is expected to implement:

        forward(batch) -> (logits5, binary_logit_or_None)

    where ``batch`` is a dict returned by ``MultiModalDataset.__getitem__``.
    When the model's ``forward`` signature does not accept a single dict
    argument, the caller should wrap it in a small adapter.

    Parameters
    ----------
    model:        Model in training mode (this function calls ``model.train()``).
    loader:       DataLoader over the training split.
    optimizer:    Already-constructed optimizer.
    loss_fn:      :class:`CombinedLoss` instance.
    device:       Target device.
    scaler:       ``torch.cuda.amp.GradScaler`` for AMP; pass a CPU-safe
                  no-op scaler when training on CPU.
    accum_steps:  Number of micro-batches to accumulate before a step.

    Returns
    -------
    float — mean loss over the epoch.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        try:
            # Move tensors to device
            batch = _batch_to_device(batch, device)

            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits5, binary_logit = model(batch)
                targets5 = batch["label"].long()
                binary_targets = batch.get("binary_label", None)

                loss = loss_fn(
                    logits5,
                    targets5,
                    binary_logit,
                    binary_targets.float() if binary_targets is not None else None,
                )
                # Scale for accumulation
                loss = loss / accum_steps

            scaler.scale(loss).backward()

            # Step every accum_steps micro-batches or at the last batch
            if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item() * accum_steps  # undo the /accum_steps scaling
            num_batches += 1

        except torch.cuda.OutOfMemoryError:
            batch_size = batch["label"].shape[0] if "label" in batch else "unknown"
            torch.cuda.empty_cache()
            raise torch.cuda.OutOfMemoryError(
                f"OOM during training with batch size {batch_size}. "
                "Consider reducing BATCH_SIZE or increasing ACCUM_STEPS."
            )

    return total_loss / num_batches if num_batches > 0 else float("nan")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 5,
) -> dict:
    """
    Run inference on *loader* and compute classification metrics.

    Parameters
    ----------
    model:       Model (this function calls ``model.eval()``).
    loader:      DataLoader over the evaluation split.
    device:      Target device.
    num_classes: Number of classes (default 5).

    Returns
    -------
    dict with keys:
        ``'macro_f1'``      — float, macro-averaged F1 across all classes.
        ``'per_class_f1'``  — list[float] of length *num_classes*.
        ``'confusion_matrix'`` — np.ndarray of shape [num_classes, num_classes].
    """
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for batch in loader:
            batch = _batch_to_device(batch, device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits5, _ = model(batch)
            preds = logits5.argmax(dim=1).cpu().tolist()
            targets = batch["label"].long().cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets)

    labels = list(range(num_classes))
    macro_f1 = float(
        f1_score(all_targets, all_preds, average="macro", labels=labels, zero_division=0)
    )
    per_class_f1 = f1_score(
        all_targets, all_preds, average=None, labels=labels, zero_division=0
    ).tolist()
    cm = confusion_matrix(all_targets, all_preds, labels=labels)

    return {
        "macro_f1":        macro_f1,
        "per_class_f1":    per_class_f1,
        "confusion_matrix": cm,
    }


# ---------------------------------------------------------------------------
# Full training loop
# ---------------------------------------------------------------------------

def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    model_name: str,
    loss_fn: CombinedLoss,
    resume_from: Optional[str] = None,
) -> TrainResult:
    """
    Full training loop with LR scheduling, checkpointing, and early stopping.

    Checkpoints are written to:
      ``{cfg.OUTPUT_DIR}/{model_name}_epoch_{epoch}.pt``  — every epoch
      ``{cfg.OUTPUT_DIR}/{model_name}_best.pt``           — when val macro-F1 improves

    Early stopping patience is 5 epochs without improvement.

    Parameters
    ----------
    model:        Model to train; must implement ``forward(batch)``.
    train_loader: DataLoader for the training split.
    val_loader:   DataLoader for the validation split.
    cfg:          Config dataclass.
    model_name:   Used to build checkpoint filenames.
    loss_fn:      :class:`CombinedLoss` instance.
    resume_from:  Optional path to a checkpoint file to resume from.

    Returns
    -------
    :class:`TrainResult` — summary of the completed run.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=cfg.LR_FACTOR,
        patience=cfg.LR_PATIENCE,
    )

    # AMP scaler — CPU-safe (enabled only on CUDA)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    start_epoch = 0
    best_val_macro_f1 = 0.0
    best_epoch = 0
    train_losses: list[float] = []
    val_macro_f1s: list[float] = []
    no_improve_count = 0
    early_stop_patience = 5

    # Optionally resume from an existing checkpoint.
    if resume_from and os.path.isfile(resume_from):
        ckpt = load_checkpoint(model, optimizer, resume_from, scheduler)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_macro_f1 = ckpt.get("val_macro_f1", 0.0)
        print(f"[trainer] Resumed from '{resume_from}' at epoch {start_epoch}.")

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    for epoch in range(start_epoch, cfg.N_EPOCHS):
        # --- Training ---
        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, scaler,
            accum_steps=cfg.ACCUM_STEPS,
        )
        train_losses.append(train_loss)

        # --- Validation ---
        val_metrics = evaluate(model, val_loader, device, num_classes=cfg.NUM_CLASSES)
        val_f1 = val_metrics["macro_f1"]
        val_macro_f1s.append(val_f1)

        # --- LR Scheduler step ---
        scheduler.step(val_f1)

        # --- Per-epoch checkpoint ---
        epoch_ckpt_path = os.path.join(
            cfg.OUTPUT_DIR, f"{model_name}_epoch_{epoch}.pt"
        )
        save_checkpoint(model, optimizer, epoch, val_f1, epoch_ckpt_path, scheduler, cfg)

        print(
            f"[trainer] Epoch {epoch:03d}  "
            f"train_loss={train_loss:.4f}  "
            f"val_macro_f1={val_f1:.4f}"
        )

        # --- Best-model checkpoint ---
        if val_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_f1
            best_epoch = epoch
            no_improve_count = 0
            best_ckpt_path = os.path.join(cfg.OUTPUT_DIR, f"{model_name}_best.pt")
            save_checkpoint(
                model, optimizer, epoch, val_f1, best_ckpt_path, scheduler, cfg
            )
            print(f"[trainer]   ↑ New best val macro-F1={val_f1:.4f} (saved to {best_ckpt_path})")
        else:
            no_improve_count += 1
            if no_improve_count >= early_stop_patience:
                print(
                    f"[trainer] Early stopping: no improvement for "
                    f"{early_stop_patience} epochs."
                )
                break

    return TrainResult(
        best_val_macro_f1=best_val_macro_f1,
        best_epoch=best_epoch,
        train_losses=train_losses,
        val_macro_f1s=val_macro_f1s,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _batch_to_device(batch: dict, device: torch.device) -> dict:
    """Move all tensors in *batch* to *device*; leave non-tensor values as-is."""
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }
