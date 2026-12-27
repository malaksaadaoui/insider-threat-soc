"""Deployment hook. Runs only after the gate returned PROMOTE.

  DeploymentBackend   abstract interface: load_adapter, swap_active, rollback, health_check
  LocalScorerBackend  the scorer used by this project: base model + adapter + the version's calibration, behind the same
                      score(events) output as BehaviorScorer (inference.py is not edited). The swap replaces the live scorer
                      under a lock, in one assignment: a scoring call sees either the old or the new version, never a mix.
  VLLMBackendStub / TGIBackendStub   documented stubs only: vLLM and TGI serve LLMs, this model is a small Transformer
                      denoiser scored in-process; they do not apply.

Shadow stage (shadow_days, default 7): a promoted candidate first gets status "shadow"; it scores the same new days as the
active version and an alert-comparison report is written (shadow_report). The swap happens with finalize_shadow once the
shadow period has passed:

    python -m behavior_agent.continual.deploy status
    python -m behavior_agent.continual.deploy finalize-shadow --data-dir data/pipeline/unified --as-of 2026-03-08
    python -m behavior_agent.continual.deploy rollback"""
from __future__ import annotations

import abc
import argparse
import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent.continual import registry as R
from behavior_agent.continual.config import CONTINUAL_DIR, ContinualConfig


class DeploymentBackend(abc.ABC):
    @abc.abstractmethod
    def load_adapter(self, version: str):
        """Prepare a version (weights + calibration) without serving it."""

    @abc.abstractmethod
    def swap_active(self, version: str) -> None:
        """Serve `version` from now on (atomic)."""

    @abc.abstractmethod
    def rollback(self) -> str:
        """Serve the previous active version again; returns it."""

    @abc.abstractmethod
    def health_check(self) -> dict:
        """State of the served version."""


class LocalScorerBackend(DeploymentBackend):
    def __init__(self, cfg: ContinualConfig, reg: R.Registry | None = None):
        self.cfg, self.reg = cfg, reg or R.Registry()
        self._lock = threading.Lock()
        self._live = None
        if self.reg.active():
            self._live = R.version_scorer(self.reg, self.reg.active(), cfg)

    @property
    def version(self) -> str | None:
        return None if self._live is None else self._live.version

    def load_adapter(self, version: str):
        s = R.version_scorer(self.reg, version, self.cfg)
        h = s.health_check()
        if not h["ok"]:
            raise RuntimeError(f"version {version} failed its health check: {h}")
        return s

    def swap_active(self, version: str, note: str = "promoted by the gate") -> None:
        new = self.load_adapter(version)                 # load outside the lock (slow), swap inside (instant)
        with self._lock:
            self.reg.set_status(version, "active", note)
            self._live = new

    def rollback(self, note: str = "rollback") -> str:
        with self._lock:
            prev = self.reg.rollback(note)
            self._live = R.version_scorer(self.reg, prev, self.cfg)
        return prev

    def health_check(self) -> dict:
        with self._lock:
            live = self._live
        return {"active": self.reg.active(), "served": None if live is None else live.version,
                **({} if live is None else live.health_check())}

    def score(self, events: pd.DataFrame) -> pd.DataFrame:
        with self._lock:
            live = self._live
        if live is None:
            raise RuntimeError("no active version")
        return live.score(events)


class VLLMBackendStub(DeploymentBackend):
    """Interface placeholder. vLLM serves large language models; the CYBERIA behaviour model is not one. Not implemented."""
    def load_adapter(self, version): raise NotImplementedError("vLLM does not apply to the FusionDenoiser")
    def swap_active(self, version): raise NotImplementedError("vLLM does not apply to the FusionDenoiser")
    def rollback(self): raise NotImplementedError("vLLM does not apply to the FusionDenoiser")
    def health_check(self): return {"ok": False, "reason": "stub"}


class TGIBackendStub(VLLMBackendStub):
    """Interface placeholder for Hugging Face TGI (LLM serving). Not implemented, does not apply."""


# ------------------------------------------------------------------ shadow stage
def shadow_report(candidate, active, table, rows, out: str | Path) -> dict:
    """Both versions score the same tokens; compare their alerts."""
    a = active.score_table(table, rows); c = candidate.score_table(table, rows)
    both = a[["module", "event_id", "user", "day"]].copy()
    both["alert_active"] = a["alert"].to_numpy(); both["alert_candidate"] = c["alert"].to_numpy()
    by_mod = both.groupby("module").agg(tokens=("event_id", "size"), alerts_active=("alert_active", "sum"),
                                        alerts_candidate=("alert_candidate", "sum")).reset_index()
    ud = both.groupby(["user", "day"])[["alert_active", "alert_candidate"]].max()
    rep = {"active": active.version, "candidate": candidate.version, "tokens": int(len(both)),
           "days": [str(both["day"].min()), str(both["day"].max())] if len(both) else None,
           "alerts": {"active": int(both["alert_active"].sum()), "candidate": int(both["alert_candidate"].sum()),
                      "both": int(((both["alert_active"] == 1) & (both["alert_candidate"] == 1)).sum()),
                      "only_active": int(((both["alert_active"] == 1) & (both["alert_candidate"] == 0)).sum()),
                      "only_candidate": int(((both["alert_active"] == 0) & (both["alert_candidate"] == 1)).sum())},
           "user_days_with_alert": {"active": int(ud["alert_active"].sum()), "candidate": int(ud["alert_candidate"].sum())},
           "by_module": by_mod.to_dict("records")}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=2, default=int), encoding="utf-8")
    return rep


def finalize_shadow(data_dir: str, as_of: str, cfg: ContinualConfig, reg: R.Registry | None = None, log=print) -> dict | None:
    """Swap the shadow candidate in when its shadow period is over (writes the alert-comparison report first)."""
    from behavior_agent.continual import tokens as T
    reg = reg or R.Registry()
    sh = [v for v in reg.versions() if reg.get(v)["status"] == "shadow"]
    if not sh:
        log("no version in shadow"); return None
    v = sh[-1]; rec = reg.get(v)
    if as_of < rec["shadow_until"]:
        log(f"{v} stays in shadow until {rec['shadow_until']}"); return None
    tab = T.token_table(T.load_events(data_dir, cfg.path_adapter))
    rows = np.flatnonzero((tab.tokens["day"] >= rec["shadow_from"]) & (tab.tokens["day"] < rec["shadow_until"]))
    be = LocalScorerBackend(cfg, reg)
    rep = shadow_report(R.version_scorer(reg, v, cfg), be._live, tab, rows, R.version_dir(v) / "shadow_report.json")
    reg.update(v, shadow_report=str(R.version_dir(v) / "shadow_report.json"))
    be.swap_active(v, note=f"shadow period {rec['shadow_from']}..{rec['shadow_until']} done")
    log(f"{v} is now active (shadow report: {rep['alerts']})")
    return rep


def main():
    from behavior_agent.continual import config as cf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status"); sub.add_parser("rollback")
    f = sub.add_parser("finalize-shadow"); f.add_argument("--data-dir", required=True); f.add_argument("--as-of", required=True)
    ap.add_argument("--config")
    a = ap.parse_args(); cfg = cf.load(a.config)
    if a.cmd == "finalize-shadow":
        finalize_shadow(a.data_dir, a.as_of, cfg)
    elif a.cmd == "rollback":
        print(json.dumps({"active": LocalScorerBackend(cfg).rollback("manual rollback (deploy CLI)")}))
        return
    print(json.dumps(LocalScorerBackend(cfg).health_check(), indent=2, default=str))


if __name__ == "__main__":
    main()
