"""A model VERSION = frozen base model (+ optional LoRA adapter) + its own calibration. Same output as BehaviorScorer.score
(module, event_id, user, timestamp, surprise, event_risk, alert, top_feature), computed with inference.py's own classes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from behavior_agent.continual import calibration as C
from behavior_agent.continual import lora
from behavior_agent.continual import tokens as T


def load_model(adapter_dir: str | Path | None = None) -> torch.nn.Module:
    """Base model, plus the adapter saved in adapter_dir (adapter.pt + adapter.json) if given."""
    m = T.load_base_model()
    if adapter_dir:
        a = Path(adapter_dir)
        meta = json.loads((a / "adapter.json").read_text(encoding="utf-8"))
        lc = meta["lora"]
        lora.attach(m, lc["r"], lc["alpha"], lc["dropout"], lc["targets"], lc["bottleneck"])
        state = torch.load(a / "adapter.pt", map_location="cpu")
        if T.sha256_file(a / "adapter.pt") != meta["hashes"]["adapter"]:
            raise ValueError(f"adapter file hash mismatch in {a}")
        lora.load_adapter_state(m, state)
    m.eval()
    return m


class VersionScorer:
    def __init__(self, model: torch.nn.Module, cal: C.Calibration | None, version: str = "candidate", top_dims: int = 3):
        self.model, self.cal, self.version, self.top_dims = model, cal, version, top_dims

    def errors(self, table: T.TokenTable, rows=None) -> dict:
        return T.table_errors(self.model, table, rows)

    def score_table(self, table: T.TokenTable, rows=None, err: dict | None = None) -> pd.DataFrame:
        if self.cal is None:
            raise RuntimeError(f"version {self.version} has no calibration")
        e = err or self.errors(table, rows)
        s = C.score(self.cal, e["mod"], e["timed"], e["e_dim"], e["e_time"], self.top_dims)
        out = table.tokens.iloc[e["rows"]].reset_index(drop=True)
        return pd.concat([out, s], axis=1)

    def score(self, events: pd.DataFrame) -> pd.DataFrame:
        """BehaviorScorer-compatible: event table -> one row per token."""
        out = self.score_table(T.token_table(events))
        return out.drop(columns=["day"])

    def health_check(self) -> dict:
        """Score a small synthetic probe: outputs must be finite and every module calibrated or flagged."""
        cfg = T.model_config(); L = 16
        g = torch.Generator().manual_seed(0)
        x = torch.randn(1, L, cfg["f_max"], generator=g).half(); mod = torch.arange(L).remainder(len(cfg["modules"])).to(torch.int8)[None]
        tf = torch.rand(1, L, 8, generator=g); real = torch.ones(1, L, dtype=torch.bool)
        with torch.no_grad():
            xr, tr, _ = T.forward(self.model, x, mod, tf, real)
        ok = bool(torch.isfinite(xr).all() and torch.isfinite(tr).all())
        thr = {} if self.cal is None else self.cal.thresholds
        return {"version": self.version, "finite_outputs": ok, "calibrated": self.cal is not None,
                "thresholds": thr, "ok": ok and self.cal is not None}
