"""
Tests for src/training/trainer.py

Coverage
--------
- save_checkpoint / load_checkpoint round-trip preserves epoch and val_macro_f1
- train_one_epoch returns a finite loss
- evaluate returns a dict with the required keys and sensible values
- train (full loop) runs without error on tiny synthetic data for 2 epochs
- build_optimizer creates separate LR groups for backbone vs head parameters
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import Config
from src.models.heads import ClassifierHead5
from src.training.losses import FocalLoss, CombinedLoss
from src.training.trainer import (
    TrainResult,
    build_optimizer,
    evaluate,
    load_checkpoint,
    save_checkpoint,
    train,
    train_one_epoch,
)


# ---------------------------------------------------------------------------
# Helpers — tiny synthetic model and dataset
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    """
    Minimal model compatible with trainer's forward(batch) interface.

    forward(batch) -> (logits5 [B,5], None)

    Accepts a batch dict with keys "tab_features" [B,79] and "label" [B].
    """

    def __init__(self) -> None:
        super().__init__()
        # Intentionally name one part 'backbone' to test differential LRs.
        self.backbone = nn.Linear(79, 32)
        self.head = nn.Linear(32, 5)

    def forward(self, batch: dict) -> tuple[torch.Tensor, None]:
        x = batch["tab_features"].float()
        return self.head(torch.relu(self.backbone(x))), None


def _make_synthetic_loader(
    batch_size: int = 4,
    n_samples: int = 16,
    num_classes: int = 5,
    seed: int = 0,
) -> DataLoader:
    """
    Build a DataLoader whose batches are dicts with the keys the trainer expects.
    """
    rng = torch.Generator()
    rng.manual_seed(seed)
    features = torch.randn(n_samples, 79, generator=rng)
    labels = torch.randint(0, num_classes, (n_samples,), generator=rng)

    class _SyntheticDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return n_samples

        def __getitem__(self, idx: int) -> dict:
            return {
                "tab_features": features[idx],
                "label":        labels[idx],
            }

    return DataLoader(_SyntheticDataset(), batch_size=batch_size, shuffle=False)


def _make_loss() -> CombinedLoss:
    return CombinedLoss(FocalLoss(gamma=2.0), binary_lambda=0.3)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tiny_model() -> _TinyModel:
    return _TinyModel()


@pytest.fixture()
def tiny_loader() -> DataLoader:
    return _make_synthetic_loader()


@pytest.fixture()
def loss_fn() -> CombinedLoss:
    return _make_loss()


@pytest.fixture()
def cfg(tmp_path: Path) -> Config:
    c = Config()
    c.OUTPUT_DIR = str(tmp_path / "models")
    c.N_EPOCHS = 2
    c.BATCH_SIZE = 4
    c.ACCUM_STEPS = 1
    c.LR_BACKBONE = 1e-4
    c.LR_HEAD = 1e-3
    c.WEIGHT_DECAY = 1e-4
    c.LR_PATIENCE = 1
    c.LR_FACTOR = 0.5
    c.NUM_CLASSES = 5
    return c


# ---------------------------------------------------------------------------
# save_checkpoint / load_checkpoint round-trip
# ---------------------------------------------------------------------------

class TestCheckpointRoundTrip:
    """The checkpoint must preserve epoch index and val_macro_f1 exactly."""

    def test_epoch_preserved(self, tiny_model: _TinyModel, tmp_path: Path) -> None:
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
        path = str(tmp_path / "test.pt")
        save_checkpoint(tiny_model, optimizer, epoch=7, val_macro_f1=0.88, path=path)

        ckpt = load_checkpoint(tiny_model, optimizer, path)
        assert ckpt["epoch"] == 7, f"Expected epoch 7, got {ckpt['epoch']}"

    def test_val_macro_f1_preserved(self, tiny_model: _TinyModel, tmp_path: Path) -> None:
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
        path = str(tmp_path / "test.pt")
        save_checkpoint(tiny_model, optimizer, epoch=3, val_macro_f1=0.75, path=path)

        ckpt = load_checkpoint(tiny_model, optimizer, path)
        assert math.isclose(ckpt["val_macro_f1"], 0.75), (
            f"Expected val_macro_f1=0.75, got {ckpt['val_macro_f1']}"
        )

    def test_model_state_preserved(self, tiny_model: _TinyModel, tmp_path: Path) -> None:
        """After load, model parameters must be element-wise identical."""
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
        path = str(tmp_path / "state_test.pt")

        # Record original weights
        original_weights = {
            k: v.clone() for k, v in tiny_model.state_dict().items()
        }
        save_checkpoint(tiny_model, optimizer, epoch=1, val_macro_f1=0.5, path=path)

        # Corrupt the model weights in memory
        with torch.no_grad():
            for p in tiny_model.parameters():
                p.fill_(999.0)

        load_checkpoint(tiny_model, optimizer, path)

        for name, original in original_weights.items():
            loaded = tiny_model.state_dict()[name]
            assert torch.allclose(original, loaded), (
                f"Parameter '{name}' differs after checkpoint round-trip"
            )

    def test_corrupt_checkpoint_returns_safe_defaults(
        self, tiny_model: _TinyModel, tmp_path: Path
    ) -> None:
        """A corrupt checkpoint must not raise; it must return epoch=0."""
        corrupt_path = str(tmp_path / "corrupt.pt")
        with open(corrupt_path, "wb") as f:
            f.write(b"not a valid checkpoint")
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
        result = load_checkpoint(tiny_model, optimizer, corrupt_path)
        assert result["epoch"] == 0

    def test_scheduler_state_preserved(self, tiny_model: _TinyModel, tmp_path: Path) -> None:
        """When a scheduler is passed, its state dict must round-trip."""
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
        # Drive one scheduler step so internal state is non-trivial.
        scheduler.step(0.5)
        lr_before = optimizer.param_groups[0]["lr"]

        path = str(tmp_path / "sched_test.pt")
        save_checkpoint(
            tiny_model, optimizer, epoch=2, val_macro_f1=0.6, path=path,
            scheduler=scheduler,
        )
        # Reset and reload
        scheduler2 = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max")
        load_checkpoint(tiny_model, optimizer, path, scheduler=scheduler2)
        # Both schedulers should produce the same last-epoch value
        assert scheduler.last_epoch == scheduler2.last_epoch


# ---------------------------------------------------------------------------
# train_one_epoch
# ---------------------------------------------------------------------------

class TestTrainOneEpoch:
    """train_one_epoch must return a finite scalar loss."""

    def test_returns_finite_loss(
        self,
        tiny_model: _TinyModel,
        tiny_loader: DataLoader,
        loss_fn: CombinedLoss,
    ) -> None:
        device = torch.device("cpu")
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
        scaler = torch.cuda.amp.GradScaler(enabled=False)  # CPU — disabled

        loss = train_one_epoch(
            tiny_model, tiny_loader, optimizer, loss_fn, device, scaler
        )
        assert math.isfinite(loss), f"Expected finite loss, got {loss}"

    def test_loss_is_positive(
        self,
        tiny_model: _TinyModel,
        tiny_loader: DataLoader,
        loss_fn: CombinedLoss,
    ) -> None:
        device = torch.device("cpu")
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        loss = train_one_epoch(
            tiny_model, tiny_loader, optimizer, loss_fn, device, scaler
        )
        assert loss > 0.0, f"Loss should be positive, got {loss}"

    def test_model_weights_updated(
        self,
        tiny_model: _TinyModel,
        tiny_loader: DataLoader,
        loss_fn: CombinedLoss,
    ) -> None:
        """Parameters must change after one epoch of training."""
        device = torch.device("cpu")
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-2)
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        before = {k: v.clone() for k, v in tiny_model.state_dict().items()}
        train_one_epoch(tiny_model, tiny_loader, optimizer, loss_fn, device, scaler)
        after = tiny_model.state_dict()

        changed = any(
            not torch.allclose(before[k], after[k]) for k in before
        )
        assert changed, "Model parameters were not updated after train_one_epoch"

    def test_gradient_accumulation_does_not_error(
        self,
        tiny_model: _TinyModel,
        loss_fn: CombinedLoss,
    ) -> None:
        """Running with accum_steps=2 must complete without error."""
        loader = _make_synthetic_loader(batch_size=4, n_samples=8)
        device = torch.device("cpu")
        optimizer = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        loss = train_one_epoch(
            tiny_model, loader, optimizer, loss_fn, device, scaler, accum_steps=2
        )
        assert math.isfinite(loss)


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

class TestEvaluate:
    """evaluate must return a dict with the three required keys."""

    def test_returns_required_keys(
        self, tiny_model: _TinyModel, tiny_loader: DataLoader
    ) -> None:
        device = torch.device("cpu")
        result = evaluate(tiny_model, tiny_loader, device, num_classes=5)

        assert "macro_f1" in result, "Missing key 'macro_f1'"
        assert "per_class_f1" in result, "Missing key 'per_class_f1'"
        assert "confusion_matrix" in result, "Missing key 'confusion_matrix'"

    def test_macro_f1_is_finite_in_range(
        self, tiny_model: _TinyModel, tiny_loader: DataLoader
    ) -> None:
        device = torch.device("cpu")
        result = evaluate(tiny_model, tiny_loader, device, num_classes=5)
        f1 = result["macro_f1"]
        assert math.isfinite(f1), f"macro_f1 is not finite: {f1}"
        assert 0.0 <= f1 <= 1.0, f"macro_f1={f1} is outside [0, 1]"

    def test_per_class_f1_length(
        self, tiny_model: _TinyModel, tiny_loader: DataLoader
    ) -> None:
        device = torch.device("cpu")
        result = evaluate(tiny_model, tiny_loader, device, num_classes=5)
        assert len(result["per_class_f1"]) == 5, (
            f"Expected 5 per-class F1 scores, got {len(result['per_class_f1'])}"
        )

    def test_confusion_matrix_shape(
        self, tiny_model: _TinyModel, tiny_loader: DataLoader
    ) -> None:
        device = torch.device("cpu")
        result = evaluate(tiny_model, tiny_loader, device, num_classes=5)
        cm = result["confusion_matrix"]
        assert isinstance(cm, np.ndarray), "confusion_matrix must be a numpy ndarray"
        assert cm.shape == (5, 5), f"Expected (5,5), got {cm.shape}"

    def test_confusion_matrix_sums_to_n_samples(
        self, tiny_model: _TinyModel, tiny_loader: DataLoader
    ) -> None:
        """All predictions must appear in the confusion matrix."""
        device = torch.device("cpu")
        result = evaluate(tiny_model, tiny_loader, device, num_classes=5)
        cm = result["confusion_matrix"]
        total = sum(len(b["label"]) for b in tiny_loader)
        assert int(cm.sum()) == total, (
            f"Confusion matrix total {cm.sum()} != dataset size {total}"
        )

    def test_macro_f1_equals_mean_of_per_class(
        self, tiny_model: _TinyModel, tiny_loader: DataLoader
    ) -> None:
        """
        macro_f1 must equal the unweighted mean of per_class_f1 values.
        Validates: Requirements 8.1, 8.5
        """
        device = torch.device("cpu")
        result = evaluate(tiny_model, tiny_loader, device, num_classes=5)
        expected = float(np.mean(result["per_class_f1"]))
        assert math.isclose(result["macro_f1"], expected, abs_tol=1e-6), (
            f"macro_f1={result['macro_f1']} != mean(per_class_f1)={expected}"
        )


# ---------------------------------------------------------------------------
# build_optimizer
# ---------------------------------------------------------------------------

class TestBuildOptimizer:
    """Differential LR groups must be created correctly."""

    def test_backbone_gets_lower_lr(self, tiny_model: _TinyModel, cfg: Config) -> None:
        optimizer = build_optimizer(tiny_model, cfg)
        lrs = [g["lr"] for g in optimizer.param_groups]
        # There should be (at least) two distinct LRs
        assert len(set(lrs)) >= 2 or len(lrs) >= 2, (
            "Expected at least two param groups (backbone vs head)"
        )
        # The backbone LR must be strictly lower than the head LR
        backbone_lrs = [
            g["lr"] for g in optimizer.param_groups
            if any(id(p) in {id(q) for q in tiny_model.backbone.parameters()} for p in g["params"])
        ]
        head_lrs = [
            g["lr"] for g in optimizer.param_groups
            if any(id(p) in {id(q) for q in tiny_model.head.parameters()} for p in g["params"])
        ]
        assert backbone_lrs, "No param group found for backbone"
        assert head_lrs, "No param group found for head"
        assert max(backbone_lrs) <= min(head_lrs), (
            f"Backbone LR {backbone_lrs} should be ≤ head LR {head_lrs}"
        )

    def test_weight_decay_applied(self, tiny_model: _TinyModel, cfg: Config) -> None:
        optimizer = build_optimizer(tiny_model, cfg)
        for g in optimizer.param_groups:
            assert g["weight_decay"] == cfg.WEIGHT_DECAY, (
                f"weight_decay {g['weight_decay']} != {cfg.WEIGHT_DECAY}"
            )

    def test_all_parameters_covered(self, tiny_model: _TinyModel, cfg: Config) -> None:
        """Every model parameter must appear in exactly one param group."""
        optimizer = build_optimizer(tiny_model, cfg)
        all_param_ids = {id(p) for p in tiny_model.parameters()}
        group_param_ids: set[int] = set()
        for g in optimizer.param_groups:
            for p in g["params"]:
                group_param_ids.add(id(p))
        assert all_param_ids == group_param_ids, (
            "Some parameters are missing from optimizer param groups"
        )


# ---------------------------------------------------------------------------
# Full training loop (integration)
# ---------------------------------------------------------------------------

class TestTrain:
    """train() must complete 2 epochs and return a valid TrainResult."""

    def test_returns_train_result(self, tiny_model: _TinyModel, cfg: Config) -> None:
        train_loader = _make_synthetic_loader(batch_size=4, n_samples=16)
        val_loader = _make_synthetic_loader(batch_size=4, n_samples=8, seed=1)
        loss_fn = _make_loss()

        result = train(
            tiny_model, train_loader, val_loader, cfg,
            model_name="tiny_test", loss_fn=loss_fn,
        )
        assert isinstance(result, TrainResult)

    def test_train_losses_length(self, tiny_model: _TinyModel, cfg: Config) -> None:
        train_loader = _make_synthetic_loader(batch_size=4, n_samples=16)
        val_loader = _make_synthetic_loader(batch_size=4, n_samples=8, seed=1)
        loss_fn = _make_loss()

        result = train(
            tiny_model, train_loader, val_loader, cfg,
            model_name="tiny_test", loss_fn=loss_fn,
        )
        # With N_EPOCHS=2, we expect exactly 2 train losses (unless early stop)
        assert len(result.train_losses) <= cfg.N_EPOCHS
        assert len(result.train_losses) > 0

    def test_all_train_losses_finite(self, tiny_model: _TinyModel, cfg: Config) -> None:
        train_loader = _make_synthetic_loader(batch_size=4, n_samples=16)
        val_loader = _make_synthetic_loader(batch_size=4, n_samples=8, seed=1)
        loss_fn = _make_loss()

        result = train(
            tiny_model, train_loader, val_loader, cfg,
            model_name="tiny_test", loss_fn=loss_fn,
        )
        for i, loss in enumerate(result.train_losses):
            assert math.isfinite(loss), f"train_losses[{i}]={loss} is not finite"

    def test_val_macro_f1s_in_range(self, tiny_model: _TinyModel, cfg: Config) -> None:
        train_loader = _make_synthetic_loader(batch_size=4, n_samples=16)
        val_loader = _make_synthetic_loader(batch_size=4, n_samples=8, seed=1)
        loss_fn = _make_loss()

        result = train(
            tiny_model, train_loader, val_loader, cfg,
            model_name="tiny_test", loss_fn=loss_fn,
        )
        for f1 in result.val_macro_f1s:
            assert 0.0 <= f1 <= 1.0, f"val_macro_f1={f1} outside [0,1]"

    def test_epoch_checkpoint_created(self, tiny_model: _TinyModel, cfg: Config) -> None:
        """An epoch checkpoint file must be written for each completed epoch."""
        train_loader = _make_synthetic_loader(batch_size=4, n_samples=16)
        val_loader = _make_synthetic_loader(batch_size=4, n_samples=8, seed=1)
        loss_fn = _make_loss()

        train(
            tiny_model, train_loader, val_loader, cfg,
            model_name="tiny_test", loss_fn=loss_fn,
        )
        output_files = list(Path(cfg.OUTPUT_DIR).glob("tiny_test_epoch_*.pt"))
        assert len(output_files) > 0, "No epoch checkpoint files were written"

    def test_best_checkpoint_created(self, tiny_model: _TinyModel, cfg: Config) -> None:
        """A best-model checkpoint must exist after training."""
        train_loader = _make_synthetic_loader(batch_size=4, n_samples=16)
        val_loader = _make_synthetic_loader(batch_size=4, n_samples=8, seed=1)
        loss_fn = _make_loss()

        train(
            tiny_model, train_loader, val_loader, cfg,
            model_name="tiny_test", loss_fn=loss_fn,
        )
        best_path = Path(cfg.OUTPUT_DIR) / "tiny_test_best.pt"
        assert best_path.exists(), f"Best checkpoint not found at {best_path}"

    def test_resume_from_checkpoint(self, tiny_model: _TinyModel, cfg: Config) -> None:
        """Training resumed from a checkpoint must not raise and must complete."""
        train_loader = _make_synthetic_loader(batch_size=4, n_samples=16)
        val_loader = _make_synthetic_loader(batch_size=4, n_samples=8, seed=1)
        loss_fn = _make_loss()

        # First run: train 1 epoch only
        cfg.N_EPOCHS = 1
        train(
            tiny_model, train_loader, val_loader, cfg,
            model_name="resume_test", loss_fn=loss_fn,
        )
        epoch_ckpt = str(Path(cfg.OUTPUT_DIR) / "resume_test_epoch_0.pt")
        assert os.path.isfile(epoch_ckpt), "Expected epoch_0 checkpoint to exist"

        # Second run: resume from that checkpoint
        cfg.N_EPOCHS = 2
        result = train(
            tiny_model, train_loader, val_loader, cfg,
            model_name="resume_test", loss_fn=loss_fn,
            resume_from=epoch_ckpt,
        )
        # The resumed run adds at most 1 more epoch (epoch 1 out of N_EPOCHS=2)
        assert isinstance(result, TrainResult)
