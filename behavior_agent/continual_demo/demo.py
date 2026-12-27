"""Two monthly cycles end to end on simulated Data Agent users, then reports/continual/DEMO.md.

    python -m behavior_agent.continual_demo.demo [--fresh]

Isolation:
  * outputs go to data/continual/demo/ (CYBERIA_CONTINUAL_DIR), never to the real data/continual/ registry
  * TRAINING company (data/continual/demo/data/train): 12 users TR001..TR012, seed 11; one legitimate lasting habit change
    (TR005, B3_new_project) and one slow attacker (TR012, S4e_email_exfiltration: weeks of documents e-mailed out)
  * EVALUATION users (data/continual/demo/data/eval): 10 other users EV001..EV010, seed 23, never trained on:
    stability EV001-EV003 (routine), plasticity EV004-EV005 (new project / travel shift late in the period),
    attack EV006-EV010 (the five simulated attack scenarios)
CERT dependency (reported): the simulator's habits are drawn around CERT r6.2 summary statistics (behavior_agent/simulate/reference.py).
The continual pipeline itself never reads them."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "data" / "continual" / "demo"
os.environ["CYBERIA_CONTINUAL_DIR"] = str(DEMO)          # before any behavior_agent.continual import

import json  # noqa: E402

import pandas as pd  # noqa: E402

START = "2026-01-01"
N_DAYS = 128                 # 2026-01-01 .. 2026-05-08
CYCLES = ["2026-04-01", "2026-05-01"]
TRAIN_PLANS = {f"TR{i:03d}": [] for i in range(1, 13)}
TRAIN_PLANS.update({"TR002": [("B1_deadline_crunch", "benign", 50)], "TR004": [("B4_software_update", "benign", 44)],
                    "TR005": [("B3_new_project", "benign", 70)],                    # legitimate lasting habit change
                    "TR008": [("B2_vacation", "benign", 60)],
                    "TR012": [("S4e_email_exfiltration", "attack", 40)]})          # slow attacker
EVAL_PLANS = {"EV001": [], "EV002": [], "EV003": [],
              "EV004": [("B3_new_project", "benign", 92)], "EV005": [("B5_travel_shift", "benign", 100)],
              "EV006": [("S1_leak", "attack", 70)], "EV007": [("S2_jobsearch_theft", "attack", 50)],
              "EV008": [("S3_keylogger", "attack", 75)], "EV009": [("S4e_email_exfiltration", "attack", 60)],
              "EV010": [("S5_cloud_upload", "attack", 80)]}


def simulate(plans: dict, seed: int, out: Path) -> pd.DataFrame:
    """Simulated Data Agent users -> raw-event store -> exporter (the live path) -> CSVs; labels kept apart."""
    from behavior_agent.simulate.generator import INTERNAL
    from behavior_agent.simulate.population import Employee
    from data_agent.export.to_cert_csv import export
    from data_agent.server.store import Store
    emps = [Employee(seed * 1000 + i, u, f"PC-{u}", START, p) for i, (u, p) in enumerate(sorted(plans.items()))]
    addrs = [f"{e.user.lower()}@{INTERNAL}" for e in emps]
    for e in emps:
        e.h.colleagues.extend(a for a in addrs if a != e.addr)
    events = [ev for d in range(N_DAYS) for e in emps for ev in e.generate_day(d)]
    out.mkdir(parents=True, exist_ok=True)
    db = out / "raw_events.db"
    for p in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm")):
        p.unlink(missing_ok=True)
    st = Store(db); st.insert_events(events); st.close()
    export(db, out / "csv", tz="UTC", infer_copy=False, dataset="all")
    (out / "csv" / "labels.csv").unlink(missing_ok=True)
    lab = pd.DataFrame([{"event_id": e.event_id, "user": e.user, "ts_utc": e.ts_utc.isoformat(), "role": e.payload.get("_label", "normal"),
                         "scenario": e.payload.get("_scenario", "")} for e in events])
    lab.to_csv(out / "labels.csv", index=False)
    return lab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", action="store_true", help="delete data/continual/demo first")
    a = ap.parse_args()
    if a.fresh and DEMO.exists():
        shutil.rmtree(DEMO)
    from behavior_agent.continual import config as cf, deploy, registry as R, replay, run_cycle, suites, weekly_check
    assert cf.CONTINUAL_DIR == DEMO
    cfg = cf.ContinualConfig()
    cf.save(cfg)
    train_dir, eval_dir = DEMO / "data" / "train", DEMO / "data" / "eval"
    log = {"settings": cfg.to_dict(), "steps": []}
    if not (train_dir / "csv" / "logon.csv").exists():
        print("simulating the training company and the evaluation users ...")
        tl = simulate(TRAIN_PLANS, 11, train_dir); el = simulate(EVAL_PLANS, 23, eval_dir)
        log["simulated"] = {"train_events": len(tl), "eval_events": len(el),
                            "train_malicious_events": int((tl["role"] == "malicious").sum()),
                            "eval_malicious_events": int((el["role"] == "malicious").sum())}
    # suites (fixed, separate users and seed)
    if not (DEMO / "suites" / "attack.npz").exists():
        print("building the fixed evaluation suites ...")
        log["suites"] = {
            "stability": suites.build("stability", eval_dir / "csv", ["EV001", "EV002", "EV003"], "2026-01-31", "2026-05-08", cfg),
            "plasticity": suites.build("plasticity", eval_dir / "csv", ["EV004", "EV005"], "2026-04-02", "2026-05-08", cfg,
                                       labels=str(eval_dir / "labels.csv")),
            "attack": suites.build("attack", eval_dir / "csv", [f"EV{i:03d}" for i in range(6, 11)], "2026-01-31", "2026-05-08", cfg,
                                   labels=str(eval_dir / "labels.csv"))}
    # verified clean baselines of the training users (the operator checked the first 30 days) -> v1.0.0
    reg = R.Registry()
    if not reg.versions():
        store = replay.AnchorStore()
        ver = {u: {"start": "2026-01-01", "end": "2026-01-30", "verified_by": "demo operator (no attack planned before day 40)"}
               for u in TRAIN_PLANS}
        (store.dir / "baseline_verified.json").write_text(json.dumps(ver, indent=2), encoding="utf-8")
        R.init(str(train_dir / "csv"), cfg, reg)
    results = []
    for k, cd in enumerate(CYCLES):
        reg = R.Registry()
        if any(reg.get(v).get("cycle_date") == cd for v in reg.versions()):
            print(f"cycle {cd} already done"); continue
        print(f"\n===== monthly cycle {k + 1}: {cd} =====")
        s = run_cycle.run(cd, str(train_dir / "csv"), cfg, reg=reg)
        results.append(s)
        until = (pd.Timestamp(cd) + pd.Timedelta(days=cfg.shadow_days)).strftime("%Y-%m-%d")
        rep = deploy.finalize_shadow(str(train_dir / "csv"), until, cfg, R.Registry())
        wk = weekly_check.run(str(train_dir / "csv"), until, cfg, R.Registry())
        log["steps"].append({"cycle": cd, "summary": s, "shadow_report": rep, "weekly_check": wk["path"]})
    reg = R.Registry()
    log["registry"] = {"active": reg.active(), "versions": {v: reg.get(v)["status"] for v in reg.versions()}}
    (DEMO / "demo_log.json").write_text(json.dumps(log, indent=2, default=str), encoding="utf-8")
    from behavior_agent.continual_demo.report import write
    print("\nreport:", write(DEMO))


if __name__ == "__main__":
    sys.exit(main())
