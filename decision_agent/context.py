"""Step 2: context of the employee of a case. Facts only; a fact nobody gave is "unknown", never a safe default.

  role, privilege, data_sensitivity   config/employees_context.yaml  ({USER: {role, privilege, data_sensitivity}})
  past_verdicts                       analyst verdicts on earlier cases of this employee (decision.db feedback table)
                                      and the closing notes of the risk engine's resolved incidents
  phish360                            data/context/phish360.csv (user, result, tested_at), result one of
                                      failed | passed | reported  (failed = clicked / submitted in a phishing test)
  sources_not_collected               data_status.json of the Behavior Agent (missing data is not behaviour)
  usual_computers                     usual_habits.json of the Behavior Agent

For the impact (risk.py), an unknown sensitivity or privilege counts as the HIGHEST level: unknown is never safe."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

from decision_agent.config import PRIVILEGE_ORDER, ROOT, SENSITIVITY_ORDER

UNKNOWN = "unknown"
EMPLOYEES = ROOT / "config" / "employees_context.yaml"
PHISH360 = ROOT / "data" / "context" / "phish360.csv"
PHISH_RESULTS = ("failed", "passed", "reported")


def _employees(path: Path) -> dict:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(k).strip().upper(): (v or {}) for k, v in (raw.get("employees") or {}).items()}


def _phish(path: Path) -> dict:
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            u = str(r.get("user", "")).strip().upper()
            res = str(r.get("result", "")).strip().lower()
            if u and res in PHISH_RESULTS:
                prev = out.get(u)
                if prev is None or str(r.get("tested_at", "")) >= prev["tested_at"]:      # the latest test wins
                    out[u] = {"result": res, "tested_at": str(r.get("tested_at", ""))}
    return out


def _json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def build(user: str, dataset: str = "unified", past_verdicts: list[dict] | None = None, resolved_notes: list[dict] | None = None,
          employees_path: Path | None = None, phish_path: Path | None = None, pipeline_dir: Path | None = None,
          demo_employees: dict | None = None) -> dict:
    """demo_employees: placeholders of config/decision.demo.yaml, used only for an employee that employees_context.yaml
    does not list (and only while demo placeholders are allowed); the context then says so."""
    u = user.upper()
    e = _employees(Path(employees_path) if employees_path else EMPLOYEES).get(u)
    source = "config/employees_context.yaml"
    if e is None and (demo_employees or {}).get(u):
        e, source = demo_employees[u], "demo placeholder (config/decision.demo.yaml)"
    elif e is None:
        e, source = {}, "not listed"
    e = e or {}
    sens = str(e.get("data_sensitivity", "")).strip().lower()
    priv = str(e.get("privilege", "")).strip().lower()
    pdir = Path(pipeline_dir) if pipeline_dir else ROOT / "data" / "pipeline" / dataset
    status = _json(pdir / "data_status.json").get(u) or {}
    habits = _json(pdir / "usual_habits.json").get(u) or {}
    ph = _phish(Path(phish_path) if phish_path else PHISH360).get(u)
    return {
        "user": u,
        "source": source,
        "role": str(e.get("role")) if e.get("role") else UNKNOWN,
        "privilege": priv if priv in PRIVILEGE_ORDER else UNKNOWN,
        "data_sensitivity": sens if sens in SENSITIVITY_ORDER else UNKNOWN,
        "past_verdicts": list(past_verdicts or []),
        "resolved_incident_notes": list(resolved_notes or []),
        "phish360": ph or {"result": UNKNOWN, "tested_at": None},
        "sources_not_collected": list(status.get("missing") or []),
        "usual_computers": [c.get("pc") for c in habits.get("computers_used") or [] if c.get("pc")],
        "unknown": [k for k, v in (("role", e.get("role")), ("privilege", priv in PRIVILEGE_ORDER),
                                   ("data_sensitivity", sens in SENSITIVITY_ORDER), ("phish360", ph)) if not v],
    }


def impact_levels(ctx: dict) -> tuple[str, str, list[str]]:
    """(sensitivity, privilege, assumptions) used for the impact: unknown -> the highest level, said out loud."""
    notes = []
    s, p = ctx["data_sensitivity"], ctx["privilege"]
    if s == UNKNOWN:
        s = SENSITIVITY_ORDER[-1]; notes.append(f"data sensitivity unknown: counted as '{s}' (unknown is never safe)")
    if p == UNKNOWN:
        p = PRIVILEGE_ORDER[-1]; notes.append(f"privilege unknown: counted as '{p}' (unknown is never safe)")
    return s, p, notes
