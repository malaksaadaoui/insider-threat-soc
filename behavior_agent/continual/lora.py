"""LoRA on the frozen FusionDenoiser (a small, tested wrapper; the PEFT library is not used).

Why not PEFT: PEFT is not installed here, and nn.MultiheadAttention does not call its projections as modules - it reads
self_attn.in_proj_weight (packed q/k/v) and self_attn.out_proj.weight directly inside F.multi_head_attention_forward (and in
the fused fast path of nn.TransformerEncoderLayer). Replacing those modules would be silently ignored. This wrapper registers
a torch parametrization on each target WEIGHT instead:

    W_effective = W_frozen + (alpha / r) * B @ A          A: (r, in), B: (out, r)

so every code path that reads the weight (functional attention, fast path, linear1/linear2) sees the adapted weight.
  * B starts at zero: an untrained adapter gives W_effective == W_frozen exactly, i.e. the base model's scores (tested).
  * every base parameter has requires_grad=False; only A and B are trained.
  * dropout (training only): a weight-level parametrization has no access to the layer input, so the LoRA dropout is applied to
    the input dimensions of the low-rank path (columns of A), one mask per forward pass. Documented assumption.

Targets (per encoder layer, configurable): self_attn.in_proj (q, k, v packed), self_attn.out_proj, linear1, linear2; optional
bottleneck MLP (bott.0, bott.3), off by default."""
from __future__ import annotations

import hashlib
import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

ALL_TARGETS = ["self_attn.in_proj", "self_attn.out_proj", "linear1", "linear2"]


class LoRAParam(nn.Module):
    def __init__(self, out_f: int, in_f: int, r: int, alpha: float, dropout: float):
        super().__init__()
        self.r, self.alpha, self.dropout = r, alpha, dropout
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, in_f))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(out_f, r))

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        A = self.A
        if self.training and self.dropout > 0:
            keep = (torch.rand(1, A.shape[1], device=A.device) >= self.dropout).to(A.dtype) / (1 - self.dropout)
            A = A * keep
        return W + self.scale * (self.B @ A).to(W.dtype)


def _target_weights(model: nn.Module, targets: list[str], bottleneck: bool):
    """(module, weight attribute name, label) of every weight to adapt."""
    out = []
    for i, layer in enumerate(model.enc.layers):
        for t in targets:
            if t == "self_attn.in_proj":
                out.append((layer.self_attn, "in_proj_weight", f"enc.layers.{i}.self_attn.in_proj_weight"))
            elif t == "self_attn.out_proj":
                out.append((layer.self_attn.out_proj, "weight", f"enc.layers.{i}.self_attn.out_proj.weight"))
            elif t in ("linear1", "linear2"):
                out.append((getattr(layer, t), "weight", f"enc.layers.{i}.{t}.weight"))
            else:
                raise ValueError(f"unknown LoRA target {t!r} (allowed: {ALL_TARGETS})")
    if bottleneck:
        out.append((model.bott[0], "weight", "bott.0.weight"))
        out.append((model.bott[3], "weight", "bott.3.weight"))
    return out


def attach(model: nn.Module, r: int = 16, alpha: float = 32, dropout: float = 0.05, targets: list[str] | None = None,
           bottleneck: bool = False, seed: int = 0) -> dict:
    """Freeze every base parameter and add LoRA to the targets. Returns {label: LoRAParam}."""
    if is_attached(model):
        raise RuntimeError("LoRA is already attached to this model")
    for p in model.parameters():
        p.requires_grad_(False)
    g = torch.random.fork_rng(devices=[])
    adapters = {}
    with g:
        torch.manual_seed(seed)
        for mod, name, label in _target_weights(model, targets or ALL_TARGETS, bottleneck):
            W = getattr(mod, name)
            lp = LoRAParam(W.shape[0], W.shape[1], r, alpha, dropout).to(W.device)
            parametrize.register_parametrization(mod, name, lp)
            adapters[label] = lp
    model._lora = {"r": r, "alpha": alpha, "dropout": dropout, "targets": list(targets or ALL_TARGETS), "bottleneck": bottleneck,
                   "labels": list(adapters)}
    return adapters


def is_attached(model: nn.Module) -> bool:
    return hasattr(model, "_lora")


def lora_modules(model: nn.Module) -> dict:
    out = {}
    for mod, name, label in _target_weights(model, model._lora["targets"], model._lora["bottleneck"]):
        out[label] = mod.parametrizations[name][0]
    return out


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for lp in lora_modules(model).values() for p in (lp.A, lp.B)]


def adapter_state(model: nn.Module) -> dict:
    return {f"{label}.{k}": getattr(lp, k).detach().cpu().clone() for label, lp in lora_modules(model).items() for k in ("A", "B")}


def load_adapter_state(model: nn.Module, state: dict) -> None:
    mods = lora_modules(model)
    expected = {f"{l}.{k}" for l in mods for k in ("A", "B")}
    if set(state) != expected:
        raise ValueError(f"adapter does not match the attached LoRA: missing {sorted(expected - set(state))[:3]}, "
                         f"unexpected {sorted(set(state) - expected)[:3]}")
    with torch.no_grad():
        for label, lp in mods.items():
            lp.A.copy_(state[f"{label}.A"]); lp.B.copy_(state[f"{label}.B"])


def base_state(model: nn.Module) -> dict:
    """The base weights (originals under the parametrizations), with the keys of model.pt."""
    out = {}
    for k, v in model.state_dict().items():
        if ".parametrizations." in k:
            if not k.endswith(".original"):
                continue                                        # LoRA A / B
            k = k.replace(".parametrizations.", ".").rsplit(".original", 1)[0]
        out[k] = v
    return out


def state_digest(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def param_counts(model: nn.Module) -> dict:
    base = sum(v.numel() for v in base_state(model).values() if v.dtype.is_floating_point)
    lora = sum(p.numel() for p in lora_parameters(model)) if is_attached(model) else 0
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"base_parameters": int(base), "lora_parameters": int(lora), "trainable_parameters": int(trainable),
            "total_parameters": int(base + lora), "trainable_share": round(trainable / max(base + lora, 1), 5)}
