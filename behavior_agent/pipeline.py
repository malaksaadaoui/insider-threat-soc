"""CYBERIA end-to-end run (daily).

    python -m behavior_agent.pipeline run                            # one shared dataset: monitored + simulated employees
    python -m behavior_agent.pipeline run --dataset synthetic        # LLM-generated scenarios only (labels used ONLY by `evaluate`)
    python -m behavior_agent.pipeline evaluate                       # compare with the generators' labels (simulated employees only)
    options: --through-day YYYY-MM-DD (last closed day to score; default yesterday)  --no-llm  --users USER1,USER2
             --path-adapter path_adapter_v1|none (default path_adapter_v1: real Windows paths rewritten into CERT shapes
             before the unchanged file preprocessing; none = original preprocessing)

Steps
  1. export      raw_events.db -> CERT CSVs (data/pipeline/<dataset>)
  2. preprocess  the training notebooks' preprocessing, frozen (behavior_agent/preprocess) + contract check
  3. score       new closed days only; the frozen model (+ the active adapter, none yet) -> raw errors + default scores
                 (data/pipeline/<dataset>/scores_<preprocessing>.db)
  4. cards       each employee's personal error scale from their clean days, causal (behavior_agent/cards.py) -> personal scores
  5. ranking     the model's alerts over the last 28 days -> one ordered list (behavior_agent/ranking.py); no written rules
  6. habits      usual habits and missing data (behavior_agent/evolution.py)
  7. risk        the final scores replace the live ones in the risk engine (behavior_agent/risk/engine.py replay): incidents stay
  8. behaviour   the Behavior Agent score (behavior_agent/behavior_score.py): suspicious periods; every new or
                 changed period writes a report (kept for a Decision Agent, removed for now)
Outputs: reports/<dataset>/<through_day>/_ranking.json, _run_summary.json, plus the latest copies in reports/<dataset>/.
The LLM never scores, never ranks, and nothing it writes is learnt from. There are no daily or weekly LLM reports: the
risk engine works all day, and the Behavior Agent investigates incidents when they open or change (service.py).
"""
from __future__ import annotations

import argparse
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from behavior_agent import artifacts, scoring
from behavior_agent.preprocess import fusion

ROOT = artifacts.ROOT
log = logging.getLogger("cyberia")

# Real Windows paths (C:/Users/<user>/Desktop/a.docx) are unknown shapes to the frozen file preprocessing; the adapter
# rewrites them into CERT shapes first (behavior_agent/preprocess/path_adapter.py). Same features, same scalers.
DEFAULT_PATH_ADAPTER = "path_adapter_v1"
ACTIVE_ADAPTER = None          # monthly LoRA adapter (data/continual/): none trained yet, the frozen model is used as is


def scores_path(csv_dir: Path, path_adapter: str | None) -> Path:
    """One incremental score store per preprocessing version: scores made with and without the adapter are never mixed
    (a store only scores days it has not scored yet, so switching versions in the same store would keep stale scores)."""
    return csv_dir / ("scores.db" if path_adapter is None else f"scores_{path_adapter}.db")


def labels_path(dataset: str) -> Path:
    """Where the generator's labels are kept (never inside the CSV folder of a unified dataset)."""
    if dataset == "unified":
        return ROOT / "data" / "pipeline" / "labels" / "unified_labels.csv"
    return ROOT / "data" / "pipeline" / dataset / "labels.csv"


def generated_users(dataset: str) -> set[str]:
    """Employees whose activity comes from a generator (only their identity is read from the labels file)."""
    p = labels_path(dataset)
    if dataset not in ("unified", "synthetic") or not p.exists():
        return set()
    return set(pd.read_csv(p, usecols=["user"], dtype=str)["user"].str.strip().str.upper())


def export_dataset(dataset: str, db: Path, tz: str | None) -> Path:
    from data_agent.export.auto_export import get_local_timezone
    from data_agent.export.to_cert_csv import export
    out = ROOT / "data" / "pipeline" / dataset
    sizes = export(db, out, tz or get_local_timezone(), dataset=dataset,
                   labels_out=labels_path(dataset) if dataset == "unified" else None)
    log.info("export %s -> %s %s", dataset, out, sizes)
    return out


def versions(path_adapter: str | None) -> dict:
    from behavior_agent import cards, ranking
    cfg = artifacts.load().model_config
    return {"model": f"{artifacts.MODEL_DIR.name}/model.pt (frozen, {cfg.get('trained_epochs')} epochs)",
            "adapter": ACTIVE_ADAPTER or "none (frozen model only)",
            "preprocessing": f"training notebooks, frozen; path adapter: {path_adapter or 'off'}",
            "personal_card": cards.CARD_VERSION, "ranking": ranking.RANKING_VERSION}


def run(dataset: str, through_day: str | None, use_llm: bool, users: list[str] | None, db: Path, tz: str | None,
        path_adapter: str | None = DEFAULT_PATH_ADAPTER, day_llm: bool = True) -> dict:
    from behavior_agent import cards, employees, history, ranking
    t0 = datetime.now()
    csv_dir = export_dataset(dataset, db, tz)
    built = fusion.build_all(csv_dir, path_adapter=path_adapter)
    events = built["events"]
    contract = fusion.contract_check(events)
    bad = {m: v for m, v in contract.items() if v["rows"] and (v["missing"] or not v["all_finite"])}
    if bad:
        raise RuntimeError(f"model input contract violated: {bad}")
    store = scoring.ScoreStore(scores_path(csv_dir, path_adapter))
    sc_info = scoring.score_new(events, store, through_day)
    sc_info["rescored_for_errors"] = store.rescored_for_errors
    through = sc_info["through_day"]
    scores = store.all_scores(); err = store.all_errors()
    scores = scores[pd.to_datetime(scores["timestamp"]) < pd.Timestamp(through) + pd.Timedelta(days=1)]
    keep = set(zip(scores["module"], scores["event_id"]))
    sel = [i for i, k in enumerate(zip(err["module"], err["event_id"])) if k in keep]
    err = {k: ([v[i] for i in sel] if isinstance(v, list) else v[sel]) for k, v in err.items()}

    stale = csv_dir / "rule_hits.csv"          # written by the removed rule detectors
    if stale.exists():
        stale.unlink()
    generated = generated_users(dataset)
    all_users = sorted(set(scores["user"]))
    reg = employees.registry(all_users, generated | (set(all_users) if dataset == "synthetic" else set()))
    card_arrays = {}
    personal, card_info = cards.compute(scores, err, reg, history.first_seen(events), scoring.scorer(), arrays_out=card_arrays)
    if card_arrays:                                 # used by live scoring (behavior_agent/live.py) during the next day
        us = sorted(card_arrays)
        np.savez_compressed(csv_dir / "cards_in_force.npz", users=np.array(us), through=np.array(through),
                            dim=np.stack([card_arrays[u][0] for u in us]), time=np.stack([card_arrays[u][1] for u in us]))
    personal.to_csv(csv_dir / "personal_scores.csv", index=False)
    (csv_dir / "cards.json").write_text(json.dumps(card_info, indent=2), encoding="utf-8")
    rank = ranking.rank(personal, through, users=all_users)

    ver = versions(path_adapter)
    base_dir = ROOT / "reports" / dataset
    out_dir = base_dir / through; out_dir.mkdir(parents=True, exist_ok=True)
    early = {"through_day": through, "dataset": dataset, "versions": ver, "policy": ranking.policy(), "status": "scored, night close running",
             "employees": [{**r, "origin": reg.get(r["user"], {}).get("origin")} for r in rank]}
    for d in (out_dir, base_dir):                   # the ranking is usable (dashboard) before the slow LLM steps
        (d / "_ranking.json").write_text(json.dumps(early, indent=2, default=str), encoding="utf-8")
    from behavior_agent import evolution
    try:                                            # usual habits, missing data, weekly timeline + weekly LLM reading
        evo_info = evolution.update(dataset, personal, built, through, use_llm and day_llm)
    except Exception as e:
        log.warning("weekly evolution failed: %s", e); evo_info = f"failed: {e}"
    if not users:                       # whole-history LLM reports are no longer written: remove old ones of this day
        for old in out_dir.glob("*.json"):
            if not old.name.startswith("_"):
                old.unlink()
    try:                                            # final scores into the risk engine (live ones replaced, no double count)
        from behavior_agent.all_events_page import details
        from behavior_agent.risk.engine import Engine
        what = details(csv_dir, path_adapter, built=built)
        fin = personal.copy()
        fin["what"] = [what.get((m, str(e))) or m for m, e in zip(fin["module"], fin["event_id"])]
        risk_info = Engine(dataset).replay(fin, through)
    except Exception as e:
        log.warning("risk engine replay failed: %s", e); risk_info = f"failed: {e}"
    # behaviour over time on the final scores; each new or changed suspicious period -> a report
    from behavior_agent.behavior_score import update_safely
    behavior_info = update_safely(dataset)
    ranking_doc = {"through_day": through, "dataset": dataset, "versions": ver, "policy": ranking.policy(),
                   "employees": [{**r, "origin": reg.get(r["user"], {}).get("origin")} for r in rank]}
    summary = {"dataset": dataset, "through_day": through, "started": t0.isoformat(timespec="seconds"),
               "seconds": round((datetime.now() - t0).total_seconds(), 1), "csv_dir": str(csv_dir.relative_to(ROOT)),
               "versions": ver, "path_adapter": path_adapter,
               "tokens_by_module": events["module"].value_counts().to_dict() if len(events) else {},
               "contract": contract, "scoring": sc_info,
               "personal_scores": {"firm_alerts": int(((personal["alert"] == 1) & ~personal["provisional"]).sum()) if len(personal) else 0,
                                   "alerts_with_module_wide_scale": int(personal["base_alert"].sum()) if len(personal) else 0},
               "ranking": [{k: r[k] for k in ("rank", "user", "score", "priority")} for r in rank]}
    for d in (out_dir, base_dir):
        (d / "_ranking.json").write_text(json.dumps(ranking_doc, indent=2, default=str), encoding="utf-8")
        (d / "_run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    summary["risk"] = risk_info
    summary["behavior"] = behavior_info
    summary["weekly_evolution"] = evo_info
    try:
        from behavior_agent import all_events_page
        summary["all_events_html"] = str(all_events_page.build(dataset, path_adapter).relative_to(ROOT))
    except Exception as e:                                          # the page is a view only: never break the run
        summary["all_events_html"] = f"failed: {e}"
    store.close()
    return summary


def main():
    load_dotenv(ROOT / ".env")
    warnings.filterwarnings("ignore", category=FutureWarning)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", choices=["unified", "real", "synthetic"], default="unified")
    r.add_argument("--through-day"); r.add_argument("--no-llm", action="store_true"); r.add_argument("--users")
    r.add_argument("--db", default=str(ROOT / "data" / "raw_events.db")); r.add_argument("--tz")
    r.add_argument("--path-adapter", default=DEFAULT_PATH_ADAPTER, help="path_adapter_v1 (default) or none")
    r.add_argument("--no-day-llm", action="store_true", help="day explanations written by code only (replaced by the LLM on a later run)")
    e = sub.add_parser("evaluate", help="compare scores and ranking with the generators' labels (simulated employees only)")
    e.add_argument("--dataset", choices=["unified", "synthetic"], default="unified")
    e.add_argument("--through-day", help="the run to evaluate (default: the latest)")
    a = ap.parse_args()
    if a.cmd == "run":
        adapter = None if str(a.path_adapter).lower() == "none" else a.path_adapter
        s = run(a.dataset, a.through_day, not a.no_llm, [x.strip().upper() for x in a.users.split(",")] if a.users else None,
                Path(a.db), a.tz, adapter, not a.no_day_llm)
        print(json.dumps({k: s[k] for k in ["dataset", "through_day", "seconds", "versions", "scoring", "personal_scores", "ranking"]},
                         indent=2, default=str))
    else:
        from behavior_agent import evaluate
        print(json.dumps(evaluate.evaluate(a.dataset, a.through_day), indent=2, default=str))


if __name__ == "__main__":
    main()
