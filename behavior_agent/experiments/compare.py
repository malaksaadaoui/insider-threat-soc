"""Controlled comparison (same metrics code for every condition):

  A  current LLM generator data (data/pipeline/synthetic, labels = scenario origin)  + original model, original scale
  B  corrected simulator (behavior_agent/simulate)                                          + original model, original scale
  C  corrected simulator                                                             + original model, personal scale
     (B and C also report "firm" alerts = alerts minus provisional ones, see behavior_agent/history.py)

    python -m behavior_agent.experiments.compare --seeds 1-10 --out reports/experiments/main

Every run: simulate -> raw-event store -> exporter -> training preprocessing -> day-by-day scoring -> metrics.
Pooled metrics concatenate the tokens of all runs of a group; per-run metrics are summarised by median and range.
The labels never reach preprocessing or scoring: they are joined to the scores afterwards."""
from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent import artifacts
from behavior_agent.experiments import metrics as M
from behavior_agent.experiments import run as R
from behavior_agent.simulate.build import build
from behavior_agent.simulate.generator import SCENARIOS

ROOT = artifacts.ROOT
log = logging.getLogger("experiments")
TIMING = {"early": 8, "late": 42}          # attack start day: inside / after the model's 30-day history window
DAYS = 80


def run_sim(work: Path, seed: int, attack: str | None, timing: str | None, profile: str, path_adapter: str | None = None) -> dict:
    d = work / f"{profile}_{attack or 'normal'}_{timing or 'none'}_s{seed}"
    meta = build(d, seed, attack, TIMING[timing] if timing else None, DAYS, profile)
    truth = pd.read_csv(d / "truth" / "events.csv")
    o = R.score_timeline(d / "cert", truth, path_adapter)
    tag = {"seed": seed, "attack": attack or "none", "timing": timing or "none", "profile": profile}
    return {"tag": tag, "truth": truth, "o": o, "meta": meta}


def run_llm_dataset(path: Path) -> dict | None:
    lab = path / "labels.csv"
    if not lab.exists():
        return None
    l = pd.read_csv(lab)
    # scenario-origin labels only: every event of an LLM "malicious" scenario is attack_context (no action-level truth)
    truth = pd.DataFrame({"event_id": l["id"], "ts_utc": l["ts_utc"], "role": np.where(l["label"] == "malicious", "attack_context", "normal")})
    o = R.score_timeline(path, truth)
    return {"tag": {"seed": None, "attack": "llm_scenarios", "timing": "n/a", "profile": "llm"}, "truth": truth, "o": o, "meta": {}}


def per_run(r: dict, cond: str) -> dict:
    m = M.evaluate(r["o"]["scores"][cond], r["truth"], r["o"]["http_events"])
    return {**r["tag"], "condition": cond, "metrics": m}


def pooled(runs: list[dict], cond: str) -> dict:
    frames, https = [], []
    for i, r in enumerate(runs):
        s = r["o"]["scores"][cond].copy(); s["event_id"] = f"r{i}_" + s["event_id"].astype(str); frames.append(s)
        if r["o"]["http_events"] is not None:
            h = r["o"]["http_events"].copy(); h["event_id"] = f"r{i}_" + h["event_id"].astype(str); https.append(h)
    S = pd.concat(frames, ignore_index=True); H = pd.concat(https, ignore_index=True) if https else None
    ev = S[S["module"] != "volume"]
    out = {"runs": len(runs)}
    for conv in M.POS:
        out[conv] = {"all_event_tokens": M.binary(ev, conv), "firm_alerts_only": M.binary(ev.assign(firm=(ev.alert == 1) & ~ev.provisional), conv, "firm"),
                     **{m: M.binary(g, conv) for m, g in ev.groupby("module")}}
        if H is not None:
            hs = H.merge(ev[ev["module"] == "http"][["event_id", "surprise", "alert"]], on="event_id", how="inner")
            other = ev[ev["module"] != "http"][["role", "surprise", "alert"]]
            out[conv]["all_event_level"] = M.binary(pd.concat([other, hs[["role", "surprise", "alert"]]], ignore_index=True), conv)
        vol = S[S["module"] == "volume"]
        out[conv]["volume_day_level"] = M.binary(vol, conv) if len(vol) else None
    out["distributions"] = M.distributions(ev)
    out["cold_start_vs_history"] = {}
    for name, g in (("history_lt_roll_days", ev[~ev["history_complete"]]), ("history_ge_roll_days", ev[ev["history_complete"]])):
        nn = g[g["role"] == "normal"]
        out["cold_start_vs_history"][name] = {"normal_tokens": int(len(nn)), "fpr": round(float(nn["alert"].mean()), 5) if len(nn) else None,
                                              "action": M.binary(g, "action"), "cert": M.binary(g, "cert")}
    return out


def summarise_runs(rows: list[dict]) -> dict:
    """Per-run quantities summarised across runs (median, min, max, n)."""
    def agg(vals):
        v = [x for x in vals if x is not None]
        return None if not v else {"median": round(float(np.median(v)), 4), "min": round(float(np.min(v)), 4), "max": round(float(np.max(v)), 4), "n": len(v)}
    det = [r["metrics"]["delay"]["cert"] for r in rows if r["metrics"]["delay"]["cert"].get("attack")]
    deta = [r["metrics"]["delay"]["action"] for r in rows if r["metrics"]["delay"]["action"].get("attack")]
    return {
        "false_alerts_per_employee_day": agg([r["metrics"]["false_alerts"]["per_employee_day"] for r in rows]),
        "false_alerts_per_day_cold_start": agg([r["metrics"]["cold_start_vs_history"]["history_lt_roll_days"]["false_alerts_per_day"] for r in rows]),
        "false_alerts_per_day_after_history": agg([r["metrics"]["cold_start_vs_history"]["history_ge_roll_days"]["false_alerts_per_day"] for r in rows]),
        "false_episodes_per_run": agg([r["metrics"]["episodes"]["false_episodes"] for r in rows]),
        "false_alerts_per_false_episode": agg([r["metrics"]["episodes"]["false_alerts_per_false_episode"] for r in rows]),
        "provisional_alerts_per_run": agg([r["metrics"]["alerts"]["provisional"] for r in rows]),
        "alerts_per_run": agg([r["metrics"]["alerts"]["total"] for r in rows]),
        "attacks_detected_cert": f"{sum(d.get('detected', False) for d in det)}/{len(det)}" if det else None,
        "attacks_detected_action": f"{sum(d.get('detected', False) for d in deta)}/{len(deta)}" if deta else None,
        "delay_hours_available_cert": agg([d.get("delay_hours_available") for d in det if d.get("detected")]),
        "delay_hours_available_action": agg([d.get("delay_hours_available") for d in deta if d.get("detected")]),
        "per_run_roc_auc_cert": agg([r["metrics"]["cert"]["all_event_tokens"]["roc_auc"] for r in rows]),
        "per_run_pr_auc_cert": agg([r["metrics"]["cert"]["all_event_tokens"]["pr_auc"] for r in rows]),
    }


def personal_absorption(runs: list[dict]) -> dict:
    tot = {"baseline_tokens": 0, "attack_tokens_in_baseline": 0, "malicious_tokens_in_baseline": 0, "attack_tokens": 0,
           "days": 0, "days_in_baseline": 0, "days_excluded_alert": 0, "days_frozen_after_episode": 0}
    for r in runs:
        p = r["o"]["scores"]["personal"]; ev = p[p["module"] != "volume"]
        att = ev["role"].isin(["malicious", "attack_context"])
        tot["baseline_tokens"] += int(ev["in_baseline"].sum()); tot["attack_tokens"] += int(att.sum())
        tot["attack_tokens_in_baseline"] += int((ev["in_baseline"] & att).sum())
        tot["malicious_tokens_in_baseline"] += int((ev["in_baseline"] & (ev["role"] == "malicious")).sum())
        for k in ("days", "days_in_baseline", "days_excluded_alert", "days_frozen_after_episode"):
            tot[k] += r["o"]["personal_info"][k]
    tot["share_of_attack_tokens_absorbed"] = round(tot["attack_tokens_in_baseline"] / tot["attack_tokens"], 4) if tot["attack_tokens"] else None
    return tot


def main():
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="1-10"); ap.add_argument("--scenarios", default="all")
    ap.add_argument("--timings", default="early,late"); ap.add_argument("--profiles", default="cert,windows")
    ap.add_argument("--llm-dataset", default=str(ROOT / "data" / "pipeline" / "synthetic"))
    ap.add_argument("--work", default=str(ROOT / "data" / "sim" / "experiments")); ap.add_argument("--out", default=str(ROOT / "reports" / "experiments" / "main"))
    ap.add_argument("--path-adapter", default=None, help="experimental file path adapter version (default: original preprocessing)")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-"); seeds = list(range(int(lo), int(hi or lo) + 1))
    scen = sorted(SCENARIOS) if a.scenarios == "all" else a.scenarios.split(",")
    work, out = Path(a.work), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); runs = []
    for profile in a.profiles.split(","):
        for seed in seeds:
            runs.append(run_sim(work, seed, None, None, profile, a.path_adapter))
            for sc in scen:
                for tm in a.timings.split(","):
                    runs.append(run_sim(work, seed, sc, tm, profile, a.path_adapter))
            log.info("profile %s seed %d done (%d runs, %.0fs)", profile, seed, len(runs), time.time() - t0)
    groups = {}
    for r in runs:
        t = r["tag"]
        groups.setdefault(("all_attacks" if t["attack"] != "none" else "normal_only", t["profile"], "any"), []).append(r)
        if t["attack"] != "none":
            groups.setdefault((t["attack"], t["profile"], t["timing"]), []).append(r)
            groups.setdefault(("all_attacks", t["profile"], t["timing"]), []).append(r)
    result = {"design": {"seeds": seeds, "scenarios": scen, "timings": TIMING, "days": DAYS, "profiles": a.profiles.split(","), "path_adapter": a.path_adapter,
                         "conditions": {"B": "simulator + original model (original scale)", "C": "simulator + original model (personal scale)",
                                        "A": "LLM generator data + original model"},
                         "label_conventions": M.__doc__},
              "runtime_seconds": None, "groups": {}}
    for (name, profile, timing), rs in sorted(groups.items()):
        key = f"{name}|{profile}|{timing}"
        result["groups"][key] = {
            "B_original": {"pooled": pooled(rs, "original"), "per_run": summarise_runs([per_run(r, "original") for r in rs])},
            "C_personal": {"pooled": pooled(rs, "personal"), "per_run": summarise_runs([per_run(r, "personal") for r in rs]),
                           "baseline_absorption": personal_absorption(rs)}}
    llm = run_llm_dataset(Path(a.llm_dataset)) if a.path_adapter is None else None
    if llm:
        result["groups"]["llm_scenarios|llm|n/a"] = {"A_original": {"pooled": pooled([llm], "original"),
                                                                    "per_run": summarise_runs([per_run(llm, "original")])}}
    result["runtime_seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    rows = []
    for key, g in result["groups"].items():
        for cond, v in g.items():
            p = v["pooled"]; cert = p["cert"]["all_event_tokens"]; act = p["action"]["all_event_tokens"]
            rows.append({"group": key, "condition": cond, "runs": p["runs"],
                         "cert_P": cert["precision"], "cert_R": cert["recall"], "FPR": cert["fpr"], "cert_ROC": cert["roc_auc"], "cert_PR": cert["pr_auc"],
                         "act_R": act["recall"], "act_ROC": act["roc_auc"], "act_PR": act["pr_auc"],
                         "FA/day": (v["per_run"]["false_alerts_per_employee_day"] or {}).get("median"),
                         "detected": v["per_run"]["attacks_detected_cert"]})
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
