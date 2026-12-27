"""Calibration of one model version (base or base + adapter) on clean Data Agent days.

An adapter changes the reconstruction errors, so scores of different versions are not on the same scale: every version gets
its own calibration, stored with it. The recipe is the training notebook's (fusion-mel-sequences.ipynb, cell 13):
  error scale  per module and feature: mean error of the calibration tokens + 1e-6 (glob_dim), same for the time error
               of timed tokens (glob_time)
  surprise     log1p(error / scale) for every feature and the time, mean of the top_dims largest, clipped at 0
  threshold    alert_quantile (99.9 %) quantile of the calibration surprises, per module
  qgrid        quantiles of the calibration surprises at the notebook's LEVELS -> event_risk = percentile
Per-employee scales are NOT part of a version: they are the personal cards' job (behavior_agent/cards.py).

Small calibration sets: a 99.9 % quantile of n surprises is close to their maximum when n < 1000. The number of calibration
tokens per module is stored and reported; a module without calibration tokens gets threshold +inf (no alert) and is
flagged "uncalibrated"."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent.continual.tokens import model_config

LEVELS = np.unique(np.r_[np.linspace(0, 1, 1001), 1 - np.logspace(-3, -7, 120)])     # notebook LEVELS


@dataclass
class Calibration:
    glob_dim: np.ndarray          # (M, F)
    glob_time: np.ndarray         # (M,)
    thresholds: dict              # module -> float
    qgrid: dict                   # module -> (len(LEVELS),)
    n_tokens: dict                # module -> calibration tokens
    meta: dict

    def save(self, folder: str | Path) -> dict:
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "calibration.npz", glob_dim=self.glob_dim, glob_time=self.glob_time, levels=LEVELS,
                            **{f"qgrid__{m}": q for m, q in self.qgrid.items()})
        (folder / "calibration.json").write_text(json.dumps({"thresholds": {m: (v if np.isfinite(v) else None) for m, v in self.thresholds.items()}, "n_tokens": self.n_tokens, **self.meta},
                                                            indent=2, default=str), encoding="utf-8")
        return {"npz": str(folder / "calibration.npz"), "json": str(folder / "calibration.json")}

    @staticmethod
    def load(folder: str | Path) -> "Calibration":
        folder = Path(folder)
        z = np.load(folder / "calibration.npz")
        j = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
        thr = {m: (float("inf") if v is None else float(v)) for m, v in j.pop("thresholds").items()}
        n = j.pop("n_tokens")
        return Calibration(z["glob_dim"], z["glob_time"], thr, {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith("qgrid__")}, n, j)


def surprise(mod: np.ndarray, timed: np.ndarray, e_dim: np.ndarray, e_time: np.ndarray, sd: np.ndarray, st: np.ndarray,
             top_dims: int) -> tuple[np.ndarray, np.ndarray]:
    """Surprise and index of the most unexpected input (vectorised version of BehaviorScorer's loop).
    sd: (n, F) scale of each token, st: (n,) time scale of each token."""
    cfg = model_config(); dims = cfg["model_args"]["mod_dims"]
    n = len(mod); sur = np.zeros(n, np.float32); top = np.zeros(n, np.int64)
    for k, d in enumerate(dims):
        w = np.flatnonzero(mod == k)
        if not len(w):
            continue
        S = np.log1p(e_dim[w, :d] / sd[w, :d])
        tcol = np.where(timed[w] > 0, np.log1p(e_time[w] / st[w]), -1.0)
        S = np.column_stack([S, tcol]).astype(np.float32)
        kk = min(top_dims, d + 1)
        sur[w] = np.clip(-np.partition(-S, kk - 1, axis=1)[:, :kk], 0, None).mean(1)
        top[w] = S.argmax(1)
    return sur, top


def fit(e_dim: np.ndarray, e_time: np.ndarray, mod: np.ndarray, timed: np.ndarray, alert_quantile: float = 0.999,
        top_dims: int = 3, meta: dict | None = None) -> Calibration:
    cfg = model_config(); mods = cfg["modules"]; dims = cfg["model_args"]["mod_dims"]; F = cfg["f_max"]
    gd = np.ones((len(mods), F), np.float32); gt = np.ones(len(mods), np.float32); n_tok = {}
    for k, d in enumerate(dims):
        w = mod == k; n_tok[mods[k]] = int(w.sum())
        if w.any():
            gd[k, :d] = e_dim[w, :d].mean(0) + 1e-6
            tw = w & (timed > 0)
            gt[k] = (e_time[tw].mean() + 1e-6) if tw.any() else 1.0
    sur, _ = surprise(mod, timed, e_dim, e_time, gd[mod], gt[mod], top_dims)
    thr, qg = {}, {}
    for k, m in enumerate(mods):
        s = sur[mod == k]
        if len(s):
            thr[m] = float(np.quantile(s, alert_quantile)); qg[m] = np.quantile(s, LEVELS).astype(np.float64)
        else:
            thr[m] = float("inf"); qg[m] = np.zeros(len(LEVELS))
    m_ = {"alert_quantile": alert_quantile, "top_dims": top_dims, "uncalibrated_modules": [m for m in mods if n_tok[m] == 0],
          "modules_with_fewer_than_1000_tokens": [m for m in mods if 0 < n_tok[m] < 1000], **(meta or {})}
    return Calibration(gd, gt, thr, qg, n_tok, m_)


def score(cal: Calibration, mod: np.ndarray, timed: np.ndarray, e_dim: np.ndarray, e_time: np.ndarray,
          top_dims: int = 3) -> pd.DataFrame:
    """surprise, event_risk, alert, top_feature of tokens, with the version's own calibration."""
    cfg = model_config(); mods = cfg["modules"]
    sur, top = surprise(mod, timed, e_dim, e_time, cal.glob_dim[mod], cal.glob_time[mod], top_dims)
    risk = np.zeros(len(mod)); thr = np.array([cal.thresholds[m] for m in mods])
    for k, m in enumerate(mods):
        w = mod == k
        if w.any():
            risk[w] = np.interp(sur[w], cal.qgrid[m], LEVELS)
    names = []
    for k, t in zip(mod, top):
        fn = cfg["scaler"][mods[int(k)]]["features"]; names.append("heure" if t >= len(fn) else fn[t])
    return pd.DataFrame({"surprise": sur, "event_risk": risk.astype(np.float32), "alert": (sur >= thr[mod]).astype(np.int8),
                         "top_feature": names})
