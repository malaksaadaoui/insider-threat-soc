"""Choose the risk thresholds on data, not by hand.

Uses the final scores on disk and, ONLY HERE, the simulation labels (which days of which simulated employee were attack
days). The engine and the LLM never read the labels. For every setting of the clocks and thresholds it replays the
evidence of every employee and measures:
  attacks found early   share of attack episodes (simulated employee + scenario) where a trigger fired on an attack day,
                        no later than the episode's last attack event
  attack days flagged   share of attack days with a trigger
  false trigger days    days with a trigger that are not attack days, per employee and per 30 active days
The chosen setting finds the most attacks while keeping false trigger days <= --max-false (per employee per 30 days);
between equal settings, the one with the fewest false trigger days.

    python -m behavior_agent.risk.evaluate               # print the table
    python -m behavior_agent.risk.evaluate --save        # also write data/pipeline/<dataset>/risk_policy.json
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
from datetime import datetime

import pandas as pd

from behavior_agent.risk import calibrate, links, policy, trigger

CLOCKS = [(3.0, 3.0), (6.0, 7.0), (12.0, 7.0), (6.0, 14.0), (12.0, 21.0)]
ACCUMULATED = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0]
PATTERN = [1.5, 2.0, 3.0, 4.0, 1e9]
CRITICAL = [3.0, 4.0, 5.0, 1e9]


def load(dataset: str) -> tuple[pd.DataFrame, dict, dict]:
    from behavior_agent.dashboard.data import Data
    d = Data(dataset); d.refresh()
    fin = d.p.copy()
    fin["what"] = [d.details.get((m, str(e))) or m for m, e in zip(fin["module"], fin["event_id"])]
    truth = d.truth["days"]                        # {user: {day: [scenario, ...]}}
    lab = pd.read_csv(d.labels, dtype=str, keep_default_na=False) if d.labels.exists() else pd.DataFrame()
    episodes = {}
    if len(lab):
        from data_agent.export.auto_export import get_local_timezone
        bad = lab[~lab["label"].isin(["normal", ""])].copy()
        ts = pd.to_datetime(bad["ts_utc"], utc=True, format="ISO8601").dt.tz_convert(get_local_timezone()).dt.tz_localize(None)
        bad["t"] = [x.timestamp() for x in ts]; bad["day"] = ts.dt.strftime("%Y-%m-%d")
        for (u, sid), g in bad.groupby(["user", bad["scenario_id"].where(bad["scenario_id"] != "", bad["scenario"])]):
            episodes[(u, sid)] = {"days": set(g["day"]), "last_t": float(g["t"].max()), "scenario": g["scenario"].iloc[0]}
    return fin, truth, episodes


def assessments(fin: pd.DataFrame, pol: dict) -> list[dict]:
    """One record per red event: the employee's risk right after it (does not depend on the thresholds)."""
    out = []
    ev = fin[fin["alert"] == 1]
    for u, g in ev.groupby("user"):
        items = []
        for r in g.sort_values("timestamp").to_dict("records"):
            c = calibrate.contribution(r["alert"], r["event_risk"], pol)
            if c <= 0:
                continue
            items.append({"module": r["module"], "event_id": str(r["event_id"]), "t": pd.Timestamp(r["timestamp"]).timestamp(),
                          "day": r["day"], "c": c, "rel": calibrate.reliability(r["card_source"], r["provisional"], pol),
                          "keys": links.keys(r["module"], r["what"]), "sig": (r["module"], r["top_feature"])})
        trigger.damping(items, pol)
        for it in items:
            a = trigger.assess(items, it["t"], pol)
            cl = trigger.cluster_of(a, (it["module"], it["event_id"]))
            out.append({"user": u, "day": it["day"], "t": it["t"], "long": a["long"], "weight": it["c"] * it["rel"], "rel": it["rel"],
                        "cl_short": cl["short"] if cl else 0.0, "cl_sources": len(cl["modules"]) if cl else 1})
    return out


def score(recs: list[dict], tr: dict, active: dict, truth: dict, episodes: dict) -> dict:
    fired = [r for r in recs if (r["weight"] >= tr["critical"] and r["rel"] >= tr["critical_min_reliability"]) or r["long"] >= tr["accumulated"]
             or (r["cl_sources"] >= tr["pattern_min_sources"] and r["cl_short"] >= tr["pattern_short"])]
    tdays = {(r["user"], r["day"]) for r in fired}
    attack_days = {(u, d) for u, dd in truth.items() for d in dd}
    found = sum(1 for (u, _), e in episodes.items()
                if any(r["user"] == u and r["day"] in e["days"] and r["t"] <= e["last_t"] + 1 for r in fired))
    false_days = len(tdays - attack_days)
    emp_30 = sum(active.values()) / 30.0
    return {"attacks_found_early": f"{found}/{len(episodes)}", "found": found,
            "attack_days_flagged": round(len(tdays & attack_days) / max(1, len(attack_days)), 3),
            "false_trigger_days": false_days, "false_per_employee_30d": round(false_days / max(emp_30, 1e-9), 3)}


def run(dataset: str = "unified", max_false: float = 2.0) -> dict:
    fin, truth, episodes = load(dataset)
    base = policy.load(dataset)
    active = fin[fin["module"] != "volume"].groupby("user")["day"].nunique().to_dict()
    rows = []
    for sh, lg in CLOCKS:
        pol = copy.deepcopy(base); pol["clocks"] = {"short_half_life_hours": sh, "long_half_life_days": lg}
        recs = assessments(fin, pol)
        for acc, pat, cri in itertools.product(ACCUMULATED, PATTERN, CRITICAL):
            tr = {**pol["trigger"], "accumulated": acc, "pattern_short": pat, "critical": cri}
            rows.append({"short_half_life_hours": sh, "long_half_life_days": lg, "accumulated": acc,
                         "pattern_short": pat if pat < 1e8 else "off", "critical": cri if cri < 1e8 else "off",
                         **score(recs, tr, active, truth, episodes)})
    df = pd.DataFrame(rows)
    ok = df[df["false_per_employee_30d"] <= max_false]
    pick = (ok if len(ok) else df).sort_values(["found", "false_per_employee_30d", "attack_days_flagged"],
                                                 ascending=[False, True, False]).iloc[0].to_dict()
    return {"table": df, "pick": pick, "episodes": len(episodes), "max_false": max_false, "employees": len(active)}


def save(dataset: str, res: dict) -> dict:
    p = res["pick"]
    out = {"version": policy.VERSION,
           "clocks": {"short_half_life_hours": p["short_half_life_hours"], "long_half_life_days": p["long_half_life_days"]},
           "trigger": {"accumulated": p["accumulated"], "pattern_short": p["pattern_short"] if p["pattern_short"] != "off" else 1e9,
                       "critical": p["critical"] if p["critical"] != "off" else 1e9},
           "calibrated": {"when": datetime.now().isoformat(timespec="seconds"), "rule": f"most simulated attacks found early with "
                          f"<= {res['max_false']} false trigger days per employee per 30 active days",
                          "attacks_found_early": p["attacks_found_early"], "attack_days_flagged": p["attack_days_flagged"],
                          "false_per_employee_30d": p["false_per_employee_30d"], "episodes": res["episodes"], "employees": res["employees"],
                          "warning": "chosen on a small simulated population: re-check on real data"}}
    policy.path(dataset).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified")
    ap.add_argument("--max-false", type=float, default=2.0)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    res = run(a.dataset, a.max_false)
    t = res["table"].sort_values(["found", "false_per_employee_30d"], ascending=[False, True])
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t.groupby("found").head(3).head(24).to_string(index=False))
    print("\npick:", json.dumps(res["pick"], default=str))
    if a.save:
        print(json.dumps(save(a.dataset, res), indent=1))


if __name__ == "__main__":
    main()
