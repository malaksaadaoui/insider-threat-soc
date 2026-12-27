"""Train adapter_v{N}: LoRA on the frozen base, continued from adapter_v{N-1}, with the ORIGINAL training objective.

Objective (copied from the training notebook fusion-mel-sequences.ipynb, cells 0, 11 and 12):
  corruption  CORRUPT_RATE = 30 % of the real tokens of a window (never all of them, only windows with >= 2 tokens), each
              with one of three corruptions chosen uniformly:
                swap_event     the token's features are replaced by those of a random token of the same module in the batch
                feature_noise  Gaussian noise (NOISE_STD = 1.5) added to the module's feature columns
                time_shift     the hour (sin, cos) rotated by 3 to 12 hours (HOUR_SHIFT), timed tokens only
  loss        per token: feature reconstruction error (mean over the module's columns) + time-head error (sin, cos), both
              measured against the CLEAN window (inference.token_errors); weights 1, and W_CORRUPT = 2 for corrupted tokens;
              loss = weighted sum / sum of weights
  training    AdamW, gradient clipping 1.0, early stopping on a held-out split with a fixed corruption seed (notebook
              eval_loss uses seed 123). Windows: max_len consecutive tokens of one user's stream, non-overlapping (notebook
              build_windows(..., MAX_LEN, MAX_LEN)).
Differences, documented: (1) only LoRA parameters are trained (base frozen); (2) no mixed precision (CPU; the notebook used
fp16 autocast on GPU); (3) batches are a fixed number of windows instead of a token budget; (4) the cosine LR schedule over
40 epochs is replaced by a constant LR with early stopping (few epochs on small data); (5) every employee is the model's
unknown user (uid 1), as at scoring time; (6) the optional penalty λ·||θ − θ_{N−1}||² pulls the adapter toward the previous
one, on top of AdamW weight decay (which pulls it toward the base)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from behavior_agent.continual import lora
from behavior_agent.continual import tokens as T
from behavior_agent.continual.config import ContinualConfig
from behavior_agent.continual.tokens import WindowSet


def batch_tensors(ws: WindowSet, idx: np.ndarray, device: str = "cpu") -> dict:
    real = torch.as_tensor(ws.real[idx], device=device)
    return {"x": torch.as_tensor(ws.x[idx], dtype=torch.float16, device=device),
            "tf": torch.as_tensor(ws.tf[idx], device=device) * real[..., None],
            "mod": torch.as_tensor(ws.mod[idx], dtype=torch.int8, device=device), "real": real}


def corrupt(b: dict, gen: torch.Generator, cfg: ContinualConfig, mod_dims: list, f_max: int):
    """The notebook's corrupt(b, gen)."""
    dev = b["x"].device
    x, tf, mod, real = b["x"].clone(), b["tf"].clone(), b["mod"], b["real"]; B, L = real.shape
    sel = (torch.rand(B, L, device=dev, generator=gen) < cfg.corrupt_rate) & real & (real.sum(1) > 1)[:, None]
    sel[sel.sum(1) == real.sum(1), 0] = False
    kind = torch.randint(0, 3, (B, L), device=dev, generator=gen)
    for k, d in enumerate(mod_dims):
        dst = (sel & (kind == 0) & (mod == k)).nonzero(); src = ((mod == k) & real).nonzero()
        if len(dst) and len(src) > 1:
            pick = src[torch.randint(len(src), (len(dst),), device=dev, generator=gen)]
            x[dst[:, 0], dst[:, 1]] = b["x"][pick[:, 0], pick[:, 1]]
    dims_t = torch.tensor(mod_dims, device=dev)
    dm = torch.arange(f_max, device=dev)[None, None, :] < dims_t[mod.long()][..., None]
    nz = (sel & (kind == 1))[..., None] & dm
    x = torch.where(nz, (x.float() + cfg.noise_std * torch.randn(x.shape, device=dev, generator=gen)).to(x.dtype), x)
    ts_ = sel & (kind == 2) & (tf[..., 4] > 0)
    lo, hi = cfg.hour_shift
    ang = (2 * math.pi / 24) * (lo + (hi - lo) * torch.rand(B, L, device=dev, generator=gen))
    s_, c_ = tf[..., 0].clone(), tf[..., 1].clone()
    tf[..., 0] = torch.where(ts_, s_ * torch.cos(ang) + c_ * torch.sin(ang), s_)
    tf[..., 1] = torch.where(ts_, c_ * torch.cos(ang) - s_ * torch.sin(ang), c_)
    return x, tf, sel


def denoising_loss(model, b: dict, gen: torch.Generator, cfg: ContinualConfig) -> tuple[torch.Tensor, int]:
    """The notebook's step(b, gen): loss of one batch and its number of real tokens."""
    inf, mc = T.inference(), T.model_config()
    mod_dims, f_max = mc["model_args"]["mod_dims"], mc["f_max"]
    xc, tfc, sel = corrupt(b, gen, cfg, mod_dims, f_max)
    xr, tr, _ = T.forward(model, xc, b["mod"], tfc, b["real"])
    ef, et, _ = inf.token_errors(xr, tr, b["x"], b["tf"], b["mod"], b["real"], torch.tensor(mod_dims, device=xr.device))
    w = b["real"].float() * (1 + (cfg.w_corrupt - 1) * sel.float())
    return ((ef + et) * w).sum() / w.sum().clamp(min=1), int(b["real"].sum())


def l2_to_previous(model, prev: dict | None, lam: float) -> torch.Tensor:
    """λ·||θ − θ_{N−1}||² over the LoRA parameters (0 without a previous adapter)."""
    if not prev or lam <= 0:
        return torch.zeros(())
    tot = torch.zeros(())
    for label, lp in lora.lora_modules(model).items():
        for k in ("A", "B"):
            tot = tot + ((getattr(lp, k) - prev[f"{label}.{k}"].to(getattr(lp, k).device)) ** 2).sum()
    return lam * tot


@torch.no_grad()
def eval_loss(model, ws: WindowSet, cfg: ContinualConfig) -> float:
    model.eval(); g = torch.Generator().manual_seed(123); tot = n = 0.0
    for s in range(0, len(ws), cfg.batch_windows):
        l, k = denoising_loss(model, batch_tensors(ws, np.arange(s, min(s + cfg.batch_windows, len(ws)))), g, cfg)
        tot += l.item() * k; n += k
    return tot / max(n, 1)


def split_validation(ds: WindowSet, cfg: ContinualConfig) -> tuple[WindowSet, WindowSet]:
    rng = np.random.default_rng(cfg.seed + 1)
    idx = rng.permutation(len(ds)); n_val = max(1, int(round(cfg.val_fraction * len(ds))))
    return ds.subset(np.sort(idx[n_val:])), ds.subset(np.sort(idx[:n_val]))


def train(ds: WindowSet, cfg: ContinualConfig, out_dir: str | Path, parent_adapter: str | Path | None = None,
          parent_version: str | None = None, log=print) -> dict:
    """Train the adapter on the replay dataset and save it (adapter only) in out_dir. Returns the training record."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    model = T.load_base_model()
    base_before = lora.state_digest(lora.base_state(model))
    base_file = lora.state_digest(torch.load(T.model_file(), map_location="cpu"))
    lora.attach(model, cfg.lora_r, cfg.lora_alpha, cfg.lora_dropout, cfg.lora_targets, cfg.lora_bottleneck, seed=cfg.seed)
    prev = None
    if parent_adapter:
        pmeta = json.loads((Path(parent_adapter) / "adapter.json").read_text(encoding="utf-8"))
        same = all(pmeta["lora"][k] == v for k, v in {"r": cfg.lora_r, "alpha": cfg.lora_alpha, "targets": cfg.lora_targets,
                                                        "bottleneck": cfg.lora_bottleneck}.items())
        if not same:
            raise ValueError("the previous adapter has other LoRA settings: continue it with the same r / alpha / targets")
        prev = torch.load(Path(parent_adapter) / "adapter.pt", map_location="cpu")
        lora.load_adapter_state(model, prev)
    params = lora.lora_parameters(model)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    tr, va = split_validation(ds, cfg)
    gen = torch.Generator().manual_seed(cfg.seed); rng = np.random.default_rng(cfg.seed)
    best = eval_loss(model, va, cfg); best_state = lora.adapter_state(model); best_ep = 0; bad = 0
    hist = [{"epoch": 0, "train": None, "validation": best, "l2_to_previous": 0.0}]
    log(f"  training: {len(tr)} windows, validation {len(va)}; validation loss before training {best:.5f}")
    t0 = time.time()
    for ep in range(1, cfg.max_epochs + 1):
        model.train(); tot = n = 0.0; pen_last = 0.0
        order = rng.permutation(len(tr))
        for s in range(0, len(tr), cfg.batch_windows):
            loss, k = denoising_loss(model, batch_tensors(tr, order[s:s + cfg.batch_windows]), gen, cfg)
            pen = l2_to_previous(model, prev, cfg.l2_prev_lambda)
            opt.zero_grad(set_to_none=True); (loss + pen).backward()
            nn.utils.clip_grad_norm_(params, cfg.grad_clip); opt.step()
            tot += loss.item() * k; n += k; pen_last = float(pen.detach())
        v = eval_loss(model, va, cfg)
        hist.append({"epoch": ep, "train": tot / max(n, 1), "validation": v, "l2_to_previous": pen_last})
        if v < best - 1e-6:
            best, best_ep, bad, best_state = v, ep, 0, lora.adapter_state(model)
        else:
            bad += 1
        log(f"  epoch {ep:>2} | train {tot / max(n, 1):.5f} | validation {v:.5f}" + (" *" if best_ep == ep else f" ({bad}/{cfg.patience})"))
        if bad >= cfg.patience:
            break
    lora.load_adapter_state(model, best_state)
    base_after = lora.state_digest(lora.base_state(model))
    if not (base_before == base_after == base_file):
        raise RuntimeError("base weights changed during training")
    torch.save(best_state, out_dir / "adapter.pt")
    meta = {"lora": {"r": cfg.lora_r, "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout, "targets": cfg.lora_targets,
                     "bottleneck": cfg.lora_bottleneck},
            "parent_version": parent_version, "parent_adapter": str(parent_adapter) if parent_adapter else None,
            "l2_prev_lambda": cfg.l2_prev_lambda, "weight_decay": cfg.weight_decay, "lr": cfg.lr,
            "params": lora.param_counts(model), "best_epoch": best_ep, "best_validation_loss": best,
            "validation_loss_before": hist[0]["validation"], "epochs_run": len(hist) - 1, "seconds": round(time.time() - t0, 1),
            "history": hist, "windows": {"train": len(tr), "validation": len(va)},
            "hashes": {"model_pt": T.sha256_file(T.model_file()), "base_weights": base_after, "adapter": T.sha256_file(out_dir / "adapter.pt")},
            "base_weights_unchanged": True}
    (out_dir / "adapter.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
