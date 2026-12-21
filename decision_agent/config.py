"""Business inputs of the Decision Agent (config/decision.yaml), the ONLY numbers it uses.

A value written "to fill" is unknown. While any value is unknown:
  * if decision.yaml allows it (demo_placeholders_allowed: true), the value comes from config/decision.demo.yaml and
    every decision is marked config_status = "demo placeholders";
  * otherwise the value stays None and the decision is marked "business inputs missing" (the action falls back to a
    human: notify_analyst, see action.py).
The code also enforces one rule whatever the file says: strong_containment always needs a human approval."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "decision.yaml"
DEMO = ROOT / "config" / "decision.demo.yaml"
TO_FILL = "to fill"
ACTIONS = ("monitor", "ticket", "notify_analyst", "reversible_containment", "strong_containment")
ALWAYS_APPROVAL = {"strong_containment"}
SENSITIVITY_ORDER = ("public", "internal", "confidential", "restricted")      # low -> high
PRIVILEGE_ORDER = ("standard", "elevated", "admin")
ACTION_FIELDS = ("cost", "disruption_if_benign", "residual_risk", "analyst_minutes")


def _read(p: Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {} if p.exists() else {}


def _walk(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _walk(v, path + (k,))
    else:
        yield path, d


def _get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _set(d, path, v):
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = v


def required_paths() -> list[tuple]:
    out = [("data_sensitivity_impact", s) for s in SENSITIVITY_ORDER]
    out += [("privilege_multiplier", p) for p in PRIVILEGE_ORDER]
    out += [("actions", a, f) for a in ACTIONS for f in ACTION_FIELDS]
    out += [("soc_capacity", "analyst_minutes_per_day")]
    return out


def load(path: Path | None = None, demo_path: Path | None = None) -> dict:
    """{"values": {...numbers...}, "status": "complete" | "demo placeholders" | "business inputs missing",
        "to_fill": [dotted keys], "from_demo": [dotted keys]}"""
    raw = _read(Path(path) if path else CONFIG)
    demo = _read(Path(demo_path) if demo_path else DEMO)
    allow_demo = bool(raw.get("demo_placeholders_allowed", False))
    vals = copy.deepcopy(raw)
    to_fill, from_demo = [], []
    for p in required_paths():
        v = _get(raw, p)
        if v is None or (isinstance(v, str) and v.strip().lower() == TO_FILL):
            to_fill.append(".".join(p))
            dv = _get(demo, p) if allow_demo else None
            if isinstance(dv, (int, float)):
                _set(vals, p, float(dv)); from_demo.append(".".join(p))
            else:
                _set(vals, p, None)
        else:
            try:
                _set(vals, p, float(v))
            except (TypeError, ValueError):
                raise ValueError(f"config/decision.yaml: {'.'.join(p)} must be a number or 'to fill', got {v!r}")
    for a in ACTIONS:
        ac = vals.setdefault("actions", {}).setdefault(a, {})
        ac["requires_approval"] = bool(ac.get("requires_approval", False)) or a in ALWAYS_APPROVAL
    missing = [k for k in to_fill if k not in from_demo]
    status = "business inputs missing" if missing else ("demo placeholders" if from_demo else "complete")
    return {"values": vals, "status": status, "to_fill": to_fill, "from_demo": from_demo, "missing": missing,
            "demo_employees": {str(k).upper(): v for k, v in (demo.get("employees") or {}).items()} if allow_demo else {}}
