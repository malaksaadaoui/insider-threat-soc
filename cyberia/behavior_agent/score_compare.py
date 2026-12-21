"""Model score vs Behavior Agent score on the simulated attacks -> reports/behavior/SCORE_COMPARISON.md (+ results.json).

Evaluation only: this is the one place that reads the simulation labels (as cyberia/risk/evaluate.py). Nothing here
changes a score; the scores were computed before, without labels (cyberia/behavior_agent/behavior_score.py).

  attack episode   (employee, scenario) from the labels: its days = local days with a malicious or attack-context event
  detected         the score flags on a day inside [first, last] day of the episode (a flag before the episode started
                   is a false flag, not an early detection)
  how early        days from the episode's first day to the first flag, and days left before its last day
  false flags      flag days outside every attack episode of that employee (honest employees: all their flag days)
Also reported, for reference: the existing risk engine (0-100 score >= 90, i.e. an incident condition met).

    python -m cyberia.behavior_agent.score_compare [--dataset unified]"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from cyberia import artifacts
from cyberia.risk import store

ROOT = artifacts.ROOT
OUT = ROOT / "reports" / "behavior"
SCORES = {"model": "model_flag", "behavior": "ba_flag", "risk_engine": "risk_flag"}


def episodes(dataset: str) -> tuple[list[dict], set[str]]:
    from cyberia.pipeline import labels_path
    p = labels_path(dataset)
    if not p.exists():
        return [], set()
    lab = pd.read_csv(p, dtype=str, keep_default_na=False)
    users = set(lab["user"].str.upper())
    bad = lab[~lab["label"].isin(["normal", ""])].copy()
    if not len(bad):
        return [], users
    from auto_export import get_local_timezone
    ts = pd.to_datetime(bad["ts_utc"], utc=True, format="ISO8601").dt.tz_convert(get_local_timezone())
    bad["day"] = ts.dt.strftime("%Y-%m-%d"); bad["user"] = bad["user"].str.upper()
    out = []
    for (u, sc), g in bad.groupby(["user", "scenario"]):
        out.append({"user": u, "scenario": sc, "start": g["day"].min(), "end": g["day"].max(), "days": sorted(set(g["day"])),
                    "events": int(len(g))})
    return sorted(out, key=lambda e: (e["user"], e["start"])), users


def daily(dataset: str, db: Path | None = None) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db or store.path(dataset)}?mode=ro", uri=True)
    try:
        d = pd.read_sql("SELECT user, day, model_score, ba_score, model_flag, ba_flag, period_id FROM ba_daily", con)
        rl = pd.read_sql("SELECT user, substr(at, 1, 10) AS day, MAX(score_after) AS risk FROM risk_log "
                         "WHERE score_after IS NOT NULL GROUP BY user, day", con)
    finally:
        con.close()
    d = d.merge(rl, on=["user", "day"], how="left")
    from cyberia.risk.trigger import ALERT_AT
    d["risk_flag"] = d["risk"].fillna(0) >= ALERT_AT
    for c in ("model_flag", "ba_flag"):
        d[c] = d[c].astype(bool)
    return d


def compare(d: pd.DataFrame, eps: list[dict], sim_users: set[str]) -> dict:
    rows = []
    for e in eps:
        g = d[(d["user"] == e["user"]) & (d["day"] >= e["start"]) & (d["day"] <= e["end"])].sort_values("day")
        r = {"user": e["user"], "scenario": e["scenario"], "start": e["start"], "end": e["end"],
             "length_days": (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days + 1, "scored_days": int(len(g))}
        for name, col in SCORES.items():
            hit = g[g[col]]
            first = hit["day"].iloc[0] if len(hit) else None
            r[name] = {"detected": first is not None, "first_flag": first,
                       "days_after_start": (pd.Timestamp(first) - pd.Timestamp(e["start"])).days if first else None,
                       "days_before_end": (pd.Timestamp(e["end"]) - pd.Timestamp(first)).days if first else None,
                       "flag_days": int(len(hit))}
        rows.append(r)
    attack = {(e["user"], day) for e in eps for day in pd.date_range(e["start"], e["end"]).strftime("%Y-%m-%d")}
    d = d[d["user"].isin(sim_users)].copy()
    d["attack"] = [(u, x) in attack for u, x in zip(d["user"], d["day"])]
    insiders = {e["user"] for e in eps}
    fp = {}
    for name, col in SCORES.items():
        n = d[~d["attack"]]
        fp[name] = {"false_flag_days": int(n[col].sum()), "normal_days": int(len(n)),
                    "per_employee_30_days": round(30.0 * n[col].sum() / max(1, len(n)), 2),
                    "honest_employees_flagged": sorted(set(n[n[col] & ~n["user"].isin(insiders)]["user"])),
                    "flag_days_on_attack_days": int(d[d["attack"]][col].sum()), "attack_days": int(d["attack"].sum())}
    agree = {}
    for lab, part in (("attack days", d[d["attack"]]), ("normal days", d[~d["attack"]])):
        m, b = part["model_flag"], part["ba_flag"]
        agree[lab] = {"both": int((m & b).sum()), "model only": int((m & ~b).sum()), "behavior only": int((~m & b).sum()),
                      "neither": int((~m & ~b).sum())}
    return {"episodes": rows, "false_flags": fp, "agreement": agree, "employees": sorted(sim_users),
            "insiders": sorted(insiders), "scored_days": int(len(d))}


def _cell(x: dict) -> str:
    if not x["detected"]:
        return "missed"
    return f"day +{x['days_after_start']} ({x['first_flag']}, {x['days_before_end']} d before end)"


def markdown(res: dict, meta: dict) -> str:
    L = ["# Model score vs Behavior Agent score on the simulated attacks", "",
         f"Generated {meta['generated']} by `python -m cyberia.behavior_agent.score_compare` on dataset `{meta['dataset']}` "
         f"({len(res['employees'])} simulated employees, {len(res['insiders'])} of them insiders, {res['scored_days']} scored "
         f"employee-days, scores through {meta['through']}).", "",
         "**Read this first.** The data are the repository's own simulated employees (`cyberia/simulate/add_employees.py`, "
         "sets v1, v2, v3), scored by the real frozen model (`model.pt`) through the real pipeline. The ground truth is the "
         "simulator's labels, read only by this report. Nothing was tuned on these labels: the Behavior Agent score uses "
         "textbook CUSUM constants and the cards' window, and the model flag is the risk policy's existing condition A. "
         "It is still a small simulated population (8 attack episodes): treat the numbers as a first check, not as "
         "performance on real employees.", "",
         "## What is compared", "",
         "| Score | What it measures | Flag |", "|---|---|---|",
         "| Model score | the day's strongest single red event (sudden anomaly), as a percentile of the reference days | "
         "condition A of the risk policy: one very rare, reliable event |",
         "| Behavior Agent score | behaviour over time: duration, cumulative drift (CUSUM vs own baseline), scenario "
         "stages in order, sources (Fisher-combined, percentile of the reference days) | CUSUM alarm: drift >= 4 sd of "
         "the employee's baseline |",
         "| Risk engine (reference) | existing two-clock risk score 0-100 | score >= 90 (an incident condition) |", "",
         "## Which attacks each score detects, and how early", "",
         "Detected = a flag on a day inside the episode (from its first to its last labelled day). `day +N` = N days "
         "after the episode started.", "",
         "| Employee | Scenario | Episode | Model score | Behavior Agent score | Risk engine |", "|---|---|---|---|---|---|"]
    for r in res["episodes"]:
        L.append(f"| {r['user']} | {r['scenario']} | {r['start']} → {r['end']} ({r['length_days']} d) | {_cell(r['model'])} | "
                 f"{_cell(r['behavior'])} | {_cell(r['risk_engine'])} |")
    n = len(res["episodes"])
    det = {k: sum(r[k]["detected"] for r in res["episodes"]) for k in SCORES}
    only_m = [f"{r['user']} {r['scenario']}" for r in res["episodes"] if r["model"]["detected"] and not r["behavior"]["detected"]]
    only_b = [f"{r['user']} {r['scenario']}" for r in res["episodes"] if r["behavior"]["detected"] and not r["model"]["detected"]]
    both = [r for r in res["episodes"] if r["behavior"]["detected"] and r["model"]["detected"]]
    earlier_b = [f"{r['user']} {r['scenario']}" for r in both if r["behavior"]["days_after_start"] < r["model"]["days_after_start"]]
    earlier_m = [f"{r['user']} {r['scenario']}" for r in both if r["model"]["days_after_start"] < r["behavior"]["days_after_start"]]
    neither = [f"{r['user']} {r['scenario']}" for r in res["episodes"] if not r["behavior"]["detected"] and not r["model"]["detected"]]
    L += ["", f"Detected: model **{det['model']}/{n}**, Behavior Agent **{det['behavior']}/{n}**, either "
          f"**{sum(r['model']['detected'] or r['behavior']['detected'] for r in res['episodes'])}/{n}** "
          f"(risk engine, reference: {det['risk_engine']}/{n}).", "",
          f"* Only the model: {', '.join(only_m) or 'none'}",
          f"* Only the Behavior Agent: {', '.join(only_b) or 'none'}",
          f"* Both, Behavior Agent earlier: {', '.join(earlier_b) or 'none'}; model earlier: {', '.join(earlier_m) or 'none'}",
          f"* Neither: {', '.join(neither) or 'none'}", "",
          "## False flags (days outside every attack episode)", "",
          "| Score | False flag days | per employee per 30 days | Honest employees flagged | Flag days on attack days |",
          "|---|---|---|---|---|"]
    for k, v in res["false_flags"].items():
        L.append(f"| {k.replace('_', ' ')} | {v['false_flag_days']} / {v['normal_days']} | {v['per_employee_30_days']} | "
                 f"{', '.join(v['honest_employees_flagged']) or 'none'} | {v['flag_days_on_attack_days']} / {v['attack_days']} |")
    L += ["", "A Behavior Agent flag lasts while the drift stays above the alarm line, so one alarm usually covers several "
          "days; a model flag is one day with one very rare event. Compare episodes found and honest employees flagged, "
          "not only day counts.", "",
          "## Where they agree", "", "| Days | Both flag | Model only | Behavior Agent only | Neither |", "|---|---|---|---|---|"]
    for k, v in res["agreement"].items():
        L.append(f"| {k} | {v['both']} | {v['model only']} | {v['behavior only']} | {v['neither']} |")
    ag = res["agreement"]
    fpm, fpb = res["false_flags"]["model"], res["false_flags"]["behavior"]
    cal = res.get("calibration_check")
    if cal:
        L += ["", "## Decision Agent: is the probability mapping informative? (leave-one-out)", "",
              "Each Behavior Agent period of a simulated employee is labelled threat / benign (it overlaps an attack episode "
              "or not). The probability of each period is computed by the Decision Agent's mapping fitted on the OTHER "
              "periods only (decision_agent/calibration.py).", "",
              "| Period | Truth | Probability (LOO) | Stages in order | Exfiltration events |", "|---|---|---|---|---|"]
        for c in cal["rows"]:
            L.append(f"| {c['period_id']} | {'threat' if c['label'] else 'benign'} | {c['p'] if c['p'] is not None else 'unknown'} | "
                     f"{c['stages_in_order']} | {c['exfiltration']} |")
        L += ["", f"Leave-one-out AUC of the probability: **{cal['auc']}** on {cal['n']} periods "
              f"(0.5 = no better than chance). {cal['reading']}"]
    L += ["", "## Reading (computed from the tables above)", "",
          f"* The two flags rarely fall on the same day: {ag['attack days']['both']} attack days and {ag['normal days']['both']} "
          f"normal days have both. The model reacts to one very rare event; the Behavior Agent to evidence that keeps coming "
          f"for days. On attack days, Behavior-only flags: {ag['attack days']['behavior only']}, model-only: "
          f"{ag['attack days']['model only']}.",
          f"* Episodes found only by the Behavior Agent: {', '.join(only_b) or 'none'}; only by the model: "
          f"{', '.join(only_m) or 'none'}; by neither: {', '.join(neither) or 'none'}.",
          f"* Cost: the Behavior Agent raises {fpb['per_employee_30_days']} false flag days per employee per 30 days, the model "
          f"{fpm['per_employee_30_days']}. Honest employees flagged: Behavior Agent {', '.join(fpb['honest_employees_flagged']) or 'none'}; "
          f"model {', '.join(fpm['honest_employees_flagged']) or 'none'} (vacations, deadlines and new projects change behaviour too).",
          f"* The risk engine (reference) {('uses the calibrated policy' if meta.get('risk_policy_calibrated') else 'runs on its DEFAULT policy (no risk_policy.json calibrated for this dataset)')}: "
          f"it combines a sudden condition with its own slow clock and flags {det['risk_engine']}/{n} episodes, at "
          f"{res['false_flags']['risk_engine']['per_employee_30_days']} false flag days per employee per 30 days.",
          "* Neither score decides anything: the Risk & Decision Agent (decision_agent/) weighs both with the context and "
          "the cost of each action.", "",
          "## Open issues", "",
          "* 8 simulated episodes are too few for rates with useful confidence intervals; re-run on real data and on a larger "
          "simulated population (`cyberia/simulate/population.py`).",
          "* The Behavior Agent score needs the employee's own card and 14 days of reference: attacks in the first weeks of "
          "an employee cannot be seen by it.",
          "* Stage labels come from what was observed on model-flagged events (source, what happened, the model's most "
          "unusual input); they are a reading aid and have not been checked against analyst judgement.", ""]
    return "\n".join(L)


def calibration_check(dataset: str, eps: list[dict], sim_users: set[str]) -> dict | None:
    """Leave-one-out probability of every simulated period, with the Decision Agent's own mapping."""
    from decision_agent import calibration
    con = sqlite3.connect(f"file:{store.path(dataset)}?mode=ro", uri=True)
    try:
        pers = [json.loads(r[0]) for r in con.execute("SELECT body FROM ba_periods")]
    finally:
        con.close()
    rows = []
    for p in pers:
        if p["user"] not in sim_users:
            continue
        hit = any(e["user"] == p["user"] and e["start"] <= p["end"] and e["end"] >= p["start"] for e in eps)
        rows.append({"period_id": p["period_id"], "label": int(hit), "x": calibration.features(p), "source": "simulation", "_p": p})
    if not rows:
        return None
    out = []
    for r in rows:
        pr = calibration.probability(rows, r["_p"])
        out.append({"period_id": r["period_id"], "label": r["label"], "p": pr["p"], "stages_in_order": r["_p"]["stages_in_order"],
                    "exfiltration": next((s["evidence"] for s in r["_p"]["stages"] if s["stage"] == "exfiltration"), 0)})
    sc = [(o["p"], o["label"]) for o in out if o["p"] is not None]
    pos = [p for p, y in sc if y]; neg = [p for p, y in sc if not y]
    auc = round(sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)), 3) if pos and neg else None
    reading = ("With this few labelled periods the mapping does not separate threats from benign periods: its "
               "probabilities should not be trusted until analysts' verdicts on real cases are added (step 8)."
               if auc is None or auc < 0.7 else "The mapping separates the labelled periods, on very few cases.")
    return {"rows": sorted(out, key=lambda o: o["period_id"]), "auc": auc, "n": len(out), "reading": reading}


def run(dataset: str = "unified", out_dir: Path | None = None) -> dict:
    eps, users = episodes(dataset)
    d = daily(dataset)
    res = compare(d, eps, users)
    try:
        res["calibration_check"] = calibration_check(dataset, eps, users)
    except Exception as e:                       # the comparison of the scores does not depend on the Decision Agent
        res["calibration_check"] = None; print("calibration check skipped:", e)
    from cyberia.risk import policy
    meta = {"generated": datetime.now().isoformat(timespec="seconds"), "dataset": dataset, "through": d["day"].max() if len(d) else None,
            "risk_policy_calibrated": bool(policy.load(dataset).get("calibrated"))}
    out = Path(out_dir) if out_dir else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "SCORE_COMPARISON.md").write_text(markdown(res, meta), encoding="utf-8")
    (out / "results.json").write_text(json.dumps({**meta, **res}, indent=1, default=str), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified")
    a = ap.parse_args()
    r = run(a.dataset)
    print(json.dumps({"episodes": [(e["user"], e["scenario"], e["model"]["first_flag"], e["behavior"]["first_flag"], e["risk_engine"]["first_flag"])
                                   for e in r["episodes"]], "false_flags": r["false_flags"]}, indent=1))


if __name__ == "__main__":
    main()
