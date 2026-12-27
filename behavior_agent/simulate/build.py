"""Simulated timeline -> the SAME path as live data: Event objects -> raw-event store (data_agent/server/store.py) -> exporter
(data_agent/export/to_cert_csv.py) -> CERT-format CSVs. Ground truth goes to a separate folder that the pipeline never reads.

    python -m behavior_agent.simulate.build --seed 1 --attack S2_jobsearch_theft --attack-day 40 --out data/sim/demo

Layout of <out>:  raw_events.db (events only, no labels) | cert/*.csv (model input) | truth/events.csv, truth/meta.json"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from behavior_agent.simulate.generator import SCENARIOS, Simulator


def build(out: str | Path, seed: int, attack: str | None = None, attack_day: int | None = None, days: int = 75,
          file_profile: str = "cert", start: str = "2026-09-01") -> dict:
    from data_agent.export.to_cert_csv import export
    from data_agent.server.store import Store
    out = Path(out); (out / "truth").mkdir(parents=True, exist_ok=True)
    events, truth, meta = Simulator(seed, days=days, start=start, file_profile=file_profile, attack=attack, attack_day=attack_day).run()
    db = out / "raw_events.db"
    for p in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm")):
        p.unlink(missing_ok=True)
    st = Store(db); st.insert_events(events); st.close()
    # explicit activities from the simulator: no copy inference (that heuristic exists for the live watchdog file agent)
    sizes = export(db, out / "cert", tz="UTC", infer_copy=False, dataset="all")
    (out / "cert" / "labels.csv").unlink(missing_ok=True)
    truth.to_csv(out / "truth" / "events.csv", index=False)
    meta["export_sizes"] = sizes
    (out / "truth" / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--attack", choices=sorted(SCENARIOS))
    ap.add_argument("--attack-day", type=int); ap.add_argument("--days", type=int, default=75)
    ap.add_argument("--file-profile", choices=["cert", "windows"], default="cert"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = build(a.out, a.seed, a.attack, a.attack_day, a.days, a.file_profile)
    print(json.dumps({k: m[k] for k in ("seed", "attack", "attack_days", "n_events", "export_sizes")}, indent=1))


if __name__ == "__main__":
    main()
