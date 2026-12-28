"""Every number of the risk method. Defaults below; `python -m behavior_agent.risk.evaluate --save` writes the thresholds it
chose on data to data/pipeline/<dataset>/risk_policy.json, which then wins over the defaults."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from behavior_agent import artifacts

VERSION = "risk_v1"
DEFAULTS = {
    "version": VERSION,
    # a red event is evidence; its weight grows with how rare it is (rarity = share of the model's CERT tokens of that
    # source with this surprise or more, from the model's own percentile grid): 1 in 1000 -> 1, 1 in 10 000 -> 2 ...
    "contribution": {"base_rarity": 1e-3, "floor_rarity": 1e-7},
    # how much the evidence can be trusted (the model compares the employee with ...)
    "reliability": {"personal": 1.0,          # ... their own card
                    "group": 0.7,             # ... other employees
                    "start scale": 0.5,       # ... an unknown employee (no clean day of their own yet)
                    "provisional": 0.3},      # ... and the event needs history the employee does not have yet
    "clocks": {"short_half_life_hours": 6.0, "long_half_life_days": 7.0},
    "linking": {"near_hours": 2.0, "alive_weight": 0.02},
    "trigger": {"critical": 4.0, "critical_min_reliability": 0.9,          # A: one very rare, reliable event
                "accumulated": 6.0,                                        # B: long risk
                "pattern_short": 2.0, "pattern_min_sources": 2,            # C: linked events of several sources
                "suspicious_share": 0.6, "monitoring": 1.0},
    "investigation": {"rise_ratio": 1.5, "llm_recent_days": 3},
    "calibrated": None,
}


def path(dataset: str) -> Path:
    return artifacts.ROOT / "data" / "pipeline" / dataset / "risk_policy.json"


def load(dataset: str) -> dict:
    pol = copy.deepcopy(DEFAULTS)
    p = path(dataset)
    if p.exists():
        try:
            saved = json.loads(p.read_text(encoding="utf-8"))
            for k, v in saved.items():
                if isinstance(v, dict) and isinstance(pol.get(k), dict):
                    pol[k].update(v)
                else:
                    pol[k] = v
        except Exception:
            pass
    return pol
