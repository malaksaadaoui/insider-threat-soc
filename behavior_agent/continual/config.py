"""All settings of the continual-learning pipeline: one dataclass, saved as / loaded from one JSON file.

    from behavior_agent.continual.config import load
    cfg = load()                       # data/continual/config.json if it exists, else the defaults below

Monthly: enough new days to learn from, slow enough to check each adapter before use."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from behavior_agent import artifacts

ROOT = artifacts.ROOT
# every output of this package lives here (never in the model folder); CYBERIA_CONTINUAL_DIR moves it (demo, tests)
CONTINUAL_DIR = Path(os.environ.get("CYBERIA_CONTINUAL_DIR") or ROOT / "data" / "continual")
CONFIG_PATH = CONTINUAL_DIR / "config.json"


@dataclass
class ContinualConfig:
    # ---------------- timescale
    cycle_day_of_month: int = 1          # the monthly cycle runs on this day; any other day needs --manual-approval
    min_days_between_cycles: int = 28    # a second cycle inside this gap also needs --manual-approval
    weekly_check_weekday: int = 0        # Monday (0 = Monday ... 6 = Sunday), for the scheduled weekly job
    window_days: int = 60                # training window length ...
    quarantine_days: int = 14            # ... ending this many days before the cycle date
    calib_days: int = 14                 # last days of the window: calibration only, never trained on
    baseline_days: int = 30              # each user's verified clean initial period (anchor source a)

    # ---------------- curation
    user_cap: float = 0.10               # max share of the training tokens one user may have (raised to 1/n_users if needed)
    analyst_labels: str = "data/continual/analyst_labels.csv"   # optional: user, day, verdict (false_positive | true_positive)

    # ---------------- replay
    new_ratio: float = 0.75              # share of NEW windows in every training dataset (the rest = anchors)
    reservoir_capacity: int = 2000       # windows kept from past cycles (anchor source c)
    use_core_workflows: bool = True      # anchor source b, if data/continual/anchors/core.npz exists
    val_fraction: float = 0.1            # held out from the replay dataset for early stopping

    # ---------------- LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: list = field(default_factory=lambda: ["self_attn.in_proj", "self_attn.out_proj", "linear1", "linear2"])
    lora_bottleneck: bool = False        # also adapt the bottleneck MLP (bott.0, bott.3)

    # ---------------- training (the original objective: behavior_agent/continual/train_cycle.py)
    lr: float = 1e-3
    weight_decay: float = 1e-3
    l2_prev_lambda: float = 1e-2         # λ of λ·||θ − θ_{N−1}||² toward the previous adapter
    max_epochs: int = 30
    patience: int = 4
    batch_windows: int = 32
    grad_clip: float = 1.0
    corrupt_rate: float = 0.30           # notebook CORRUPT_RATE
    noise_std: float = 1.5               # notebook NOISE_STD
    hour_shift: list = field(default_factory=lambda: [3, 12])   # notebook HOUR_SHIFT
    w_corrupt: float = 2.0               # notebook W_CORRUPT

    # ---------------- calibration (the notebook's recipe, on Data Agent clean days)
    alert_quantile: float = 0.999
    top_dims: int = 3

    # ---------------- evaluation gate
    stability_max_rel_degradation: float = 0.02
    plasticity_min_rel_gain: float = 0.01
    attack_suite_enabled: bool = True
    attack_max_rel_drop: float = 0.02
    rate_floor: float = 1e-3             # relative change of a rate is computed against max(rate, floor) (a 0 -> 0.0001 FPR is not "infinite")
    bootstrap: int = 1000
    ci: float = 0.95

    # ---------------- deployment
    shadow_days: int = 7                 # 0 = swap right after PROMOTE

    seed: int = 42
    path_adapter: str = "path_adapter_v1"

    def to_dict(self) -> dict:
        return asdict(self)


def load(path: str | Path | None = None) -> ContinualConfig:
    p = Path(path) if path else CONFIG_PATH
    if not p.exists():
        return ContinualConfig()
    raw = json.loads(p.read_text(encoding="utf-8"))
    known = {f.name for f in fields(ContinualConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown settings in {p}: {sorted(unknown)}")
    return ContinualConfig(**raw)


def save(cfg: ContinualConfig, path: str | Path | None = None) -> Path:
    p = Path(path) if path else CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    return p
