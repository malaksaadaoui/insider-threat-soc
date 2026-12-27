"""Reset the shared event store to the PRESENTATION COMPANY (normal >> suspicious) and run the whole chain on it.

    uv run python -m behavior_agent.simulate.demo_reset            # stop the server, agents and service first
    uv run python -m behavior_agent.simulate.demo_reset --no-llm   # same, without the AI recommendations

What it does
  1. refuses to run while the ingest server or the Data Agent is running (they write to the same database)
  2. backs up everything it changes into data/backups/demo_reset_<time>/
  3. keeps the REAL employees' events (and SYNTH01, the LLM scenario generator) and removes the earlier simulated
     employees (EMP001-EMP011, MALEK, OMAR, RAMI)
  4. adds the presentation company: add_employees set "demo" (20 employees over 150 days, 3 insiders)
  5. turns the Data Agent's "population" agent off in config/config.json (it simulates 4 employees, 2 of them insiders:
     not a realistic company)
  6. runs the pipeline (scores, cards, risk engine, Behavior Agent) and the Decision Agent for the suspicious employees

Nothing else is touched (model, code, your verdicts are in the backup)."""
from __future__ import annotations

import argparse
import json
import shutil
import socket
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from behavior_agent import artifacts

ROOT = artifacts.ROOT
RAW = ROOT / "data" / "raw_events.db"
OLD_SIMULATED = {f"EMP{i:03d}" for i in range(1, 12)} | {"MALEK", "OMAR", "RAMI"}
DEMO = "demo"


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def check_stopped() -> list[str]:
    why = []
    if _port_open(8000):
        why.append("the ingest server is running (port 8000): stop terminal 1")
    if RAW.exists():
        con = sqlite3.connect(f"file:{RAW}?mode=ro", uri=True)
        try:
            h = con.execute("SELECT MAX(received_at) FROM heartbeats").fetchone()[0]
        finally:
            con.close()
        if h and time.time() - h < 120:
            why.append("the Data Agent sent a heartbeat less than 2 minutes ago: stop terminal 2")
    if _port_open(8050):
        why.append("the dashboard / Behavior Agent service is running (port 8050): stop terminal 5")
    return why


def backup(dest: Path) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    saved = []
    for p in [RAW, RAW.with_name(RAW.name + "-wal"), RAW.with_name(RAW.name + "-shm"), ROOT / "data" / "population_state.pkl",
              ROOT / "config" / "config.json"]:
        if p.exists():
            shutil.copy2(p, dest / p.name); saved.append(str(p.relative_to(ROOT)))
    # distinct names in the backup: data/pipeline/unified and reports/unified must not land in the same folder
    for d, name in [(ROOT / "data" / "pipeline" / "unified", "pipeline_unified"), (ROOT / "data" / "pipeline" / "unified_live", "pipeline_unified_live"),
                     (ROOT / "reports" / "unified", "reports_unified")]:
        if d.exists():
            shutil.move(str(d), str(dest / name)); saved.append(f"{d.relative_to(ROOT)} (moved to {name})")
    return saved


def rebuild_store() -> dict:
    """A new raw_events.db: the kept employees' events and heartbeats, nothing of the earlier simulated employees."""
    from data_agent.server.store import Store
    con = sqlite3.connect(str(RAW)); con.execute("PRAGMA wal_checkpoint(FULL)"); con.close()
    old = RAW.with_name("raw_events.db.before_demo")
    if old.exists():
        old.unlink()
    RAW.replace(old)
    for x in (RAW.with_name(RAW.name + "-wal"), RAW.with_name(RAW.name + "-shm")):
        if x.exists():
            x.unlink()
    Store(RAW).close()                                    # empty store, same schema as the ingest server's
    con = sqlite3.connect(str(RAW))
    try:
        con.execute("ATTACH DATABASE ? AS old", (str(old),))
        q = ",".join("?" * len(OLD_SIMULATED))
        kept = con.execute(f"INSERT INTO raw_events SELECT * FROM old.raw_events WHERE upper(user) NOT IN ({q})", sorted(OLD_SIMULATED)).rowcount
        con.execute("INSERT INTO heartbeats SELECT * FROM old.heartbeats")
        users = [u for (u,) in con.execute("SELECT DISTINCT user FROM raw_events ORDER BY user")]
        con.commit()
        con.execute("DETACH DATABASE old")
    finally:
        con.close()
    old.unlink()
    return {"kept_events": kept, "kept_users": users}


def population_off() -> bool:
    p = ROOT / "config" / "config.json"
    if not p.exists():
        return False
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if "population" not in cfg.get("agents", []):
        return False
    cfg["agents"] = [a for a in cfg["agents"] if a != "population"]
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pk = ROOT / "data" / "population_state.pkl"
    if pk.exists():
        pk.unlink()                                     # saved in the backup
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-llm", action="store_true", help="skip the AI recommendations (faster, no API calls)")
    a = ap.parse_args()
    why = check_stopped()
    if why:
        raise SystemExit("Not now:\n  - " + "\n  - ".join(why) + "\nStop them, then run this again.")
    dest = ROOT / "data" / "backups" / f"demo_reset_{datetime.now():%Y%m%d-%H%M%S}"
    print("1/5 backup ->", dest.relative_to(ROOT)); [print("     ", s) for s in backup(dest)]
    r = rebuild_store(); print(f"2/5 kept {r['kept_events']} events of {', '.join(r['kept_users']) or 'nobody'}; earlier simulated employees removed")
    import sys
    from behavior_agent.simulate import add_employees
    sys.argv = ["add_employees", "--set", DEMO, "--db", str(RAW)]
    print("3/5 presentation company"); add_employees.main()
    print("4/5 population agent", "turned off in config/config.json" if population_off() else "already off")
    print("5/5 pipeline (a few minutes)")
    from behavior_agent import pipeline
    s = pipeline.run("unified", None, not a.no_llm, None, RAW, None)
    print("    suspicious employees:", [c["user"] for c in __import__("behavior_agent.dashboard.soc", fromlist=["x"]).Soc(
        __import__("behavior_agent.dashboard.data", fromlist=["x"]).Data("unified")).cases()["cases"]])
    if not a.no_llm:
        from decision_agent import agent as decision
        for u in decision.pending("unified", limit=50):
            rec = decision.recommend("unified", u, origin="auto")
            print(f"    AI recommendation {rec['rec_id']}: {rec['status']} {rec.get('priority') or ''}")
    print(f"done. Backup: {dest.relative_to(ROOT)}. Start the server, the agents and the service again.")


if __name__ == "__main__":
    main()
