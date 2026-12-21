"""The Behavior Agent, always on: one command starts the agent and the dashboard.

    python -m cyberia.behavior_agent.service                 # agent + dashboard on http://127.0.0.1:8050
    python -m cyberia.behavior_agent.service --no-dashboard
    python -m cyberia.behavior_agent.service --no-llm        # everything except the LLM texts

What it does, by itself:
  * every LIVE_SECONDS seconds: LIVE scoring (L1) of today's new events (cyberia/behavior_agent/live.py), with the card
    saved by the last night. These scores are marked "live"; they are replaced by the night scores.
  * every night at NIGHT_TIME: the close of yesterday (cyberia.pipeline run): FINAL scores, cards, attention priority,
    usual habits, missing data, and the risk engine's replay of the final scores. No daily or weekly LLM report.
  * after every live pass: the RISK ENGINE (cyberia/risk/) updates each employee's risk and opens or updates incidents;
    then the Behavior Agent score (behavior_score.py) is recomputed, and every new or changed suspicious period writes a
    report that the Risk & Decision Agent (decision_agent/) handles once (event-driven; the night close does the same);
    an investigator thread asks the Behavior Agent (investigate.py) to investigate new or meaningfully changed incidents.
  * on start: if a closed day was never closed (the computer was off at night), it closes it first (catch-up).
Live scoring has its own thread and its own export folder (data/pipeline/<dataset>_live), so it keeps running while the
night close works. One lock file: one agent at a time. State: data/pipeline/<dataset>/agent_state.json.
The risk engine and incidents are deterministic (cyberia/risk/); the LLM explains, it decides nothing; the administrator closes incidents.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from cyberia import artifacts

ROOT = artifacts.ROOT
log = logging.getLogger("cyberia.service")
LIVE_SECONDS = 60
NIGHT_TIME = "00:30"


def state_path(dataset: str) -> Path:
    return ROOT / "data" / "pipeline" / dataset / "agent_state.json"


def lock_path(dataset: str) -> Path:
    return ROOT / "data" / "pipeline" / dataset / "agent.lock"


def read_state(dataset: str) -> dict:
    p = state_path(dataset)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def _alive(pid: int) -> bool:
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
            return str(pid) in out
        os.kill(pid, 0); return True
    except Exception:
        return False


class Agent:
    def __init__(self, dataset: str, use_llm: bool, live_seconds: int, night_time: str):
        self.dataset, self.use_llm, self.live_seconds, self.night_time = dataset, use_llm, live_seconds, night_time
        self.state = read_state(dataset)
        if self.state.get("last_error"):            # a problem of an earlier run is kept in the file, not shown as current
            self.state["previous_run_error"] = self.state.pop("last_error")
        self.state.update({"pid": os.getpid(), "started": datetime.now().isoformat(timespec="seconds"), "dataset": dataset,
                           "live_every_seconds": live_seconds, "night_close_at": night_time, "llm": use_llm,
                           "night_running": False, "live_running": False})
        self._save_lock = threading.Lock()
        self.stop = threading.Event()

    def save(self, **kw):
        with self._save_lock:
            self.state.update(kw)
            self.state["status"] = ("night close running" if self.state.get("night_running") else
                                    "live scoring" if self.state.get("live_running") else self.state.get("status", "idle"))
            if self.state["status"] in ("night close running", "live scoring") and not (self.state.get("night_running") or self.state.get("live_running")):
                self.state["status"] = "idle"
            p = state_path(self.dataset); tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(self.state, indent=1, default=str), encoding="utf-8"); tmp.replace(p)

    def final_day(self) -> str | None:
        p = ROOT / "reports" / self.dataset / "_ranking.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        return None if d.get("status") in ("scored, reports pending", "scored, night close running") else d.get("through_day")

    def next_night(self, now: datetime) -> datetime:
        h, m = map(int, self.night_time.split(":"))
        t = now.replace(hour=h, minute=m, second=0, microsecond=0)
        return t if t > now else t + timedelta(days=1)

    def night_due(self, now: datetime) -> bool:
        """The last closed day (yesterday) is not closed yet, and it is past the night time (or catch-up after it)."""
        yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        h, m = map(int, self.night_time.split(":"))
        past_time = now >= now.replace(hour=h, minute=m, second=0, microsecond=0)
        fd = self.final_day()
        return past_time and (fd is None or fd < yesterday)

    def night(self):
        from cyberia import pipeline
        self.save(night_running=True, night_started=datetime.now().isoformat(timespec="seconds"))
        log.info("night close: start")
        try:
            s = pipeline.run(self.dataset, None, self.use_llm, None, ROOT / "data" / "raw_events.db", None)
            live_file = ROOT / "data" / "pipeline" / self.dataset / "live_scores.csv"
            if live_file.exists():          # the closed day now has final scores; the open day is re-scored live next
                live_file.unlink()
            self.save(night_running=False, last_final={"through_day": s["through_day"], "finished": datetime.now().isoformat(timespec="seconds"),
                                                 "seconds": s["seconds"],
                                                 "weekly_evolution": s.get("weekly_evolution")}, last_error=None)
            log.info("night close: done through %s", s["through_day"])
        except Exception as e:
            log.exception("night close failed")
            self.save(night_running=False, last_error={"when": datetime.now().isoformat(timespec="seconds"), "step": "night close", "error": str(e)[:500]})

    def live(self):
        from cyberia.behavior_agent import live
        self.save(live_running=True)
        try:
            r = live.run_once(self.dataset)
            rows = r.pop("_rows", None)
            risk = None
            if rows is not None and len(rows):          # the risk engine: every new or changed score, right away
                from cyberia.risk.engine import Engine
                try:
                    res = Engine(self.dataset).process(rows, "live")
                    risk = {k: res[k] for k in ("new", "changed", "assessed", "incidents_opened", "evidence_attached")}
                except Exception as e:
                    log.exception("risk engine failed")
                    risk = {"error": str(e)[:300]}
                if risk and "error" not in risk and (risk["new"] or risk["changed"]):
                    from cyberia.behavior_agent.behavior_score import update_and_decide
                    risk["behavior_and_decisions"] = update_and_decide(self.dataset)
            now = datetime.now()
            self.save(live_running=False, last_live={**r, "finished": now.isoformat(timespec="seconds")}, last_risk=risk,
                      next_live=(now + timedelta(seconds=self.live_seconds)).isoformat(timespec="seconds"))
        except Exception as e:
            log.exception("live scoring failed")
            self.save(live_running=False, last_error={"when": datetime.now().isoformat(timespec="seconds"), "step": "live", "error": str(e)[:500]})

    def live_loop(self):
        while not self.stop.is_set():
            self.live()
            self.stop.wait(self.live_seconds)

    def investigator_loop(self):
        """The Behavior Agent investigates incidents that are new or changed meaningfully (never every event)."""
        from cyberia.behavior_agent import investigate
        while not self.stop.is_set():
            if self.use_llm:
                for iid in investigate.pending(self.dataset):
                    try:
                        r = investigate.investigate(self.dataset, iid)
                        log.info("investigation %s: %s", iid, r["status"])
                        self.save(last_investigation={"incident": iid, "status": r["status"], "finished": datetime.now().isoformat(timespec="seconds")})
                    except Exception as e:
                        log.exception("investigation %s failed", iid)
                        self.save(last_investigation={"incident": iid, "status": "failed", "error": str(e)[:300]})
            self.stop.wait(15)

    def loop(self, once: bool = False):
        lock = lock_path(self.dataset)
        if lock.exists():
            try:
                pid = int(lock.read_text().strip() or 0)
            except ValueError:
                pid = 0
            if pid and pid != os.getpid() and _alive(pid):
                raise SystemExit(f"the Behavior Agent is already running (pid {pid})")
        lock.write_text(str(os.getpid()))
        try:
            if once:
                if self.night_due(datetime.now()):
                    self.night()
                self.live()
                return
            threading.Thread(target=self.live_loop, name="live", daemon=True).start()     # live keeps going during the night close
            threading.Thread(target=self.investigator_loop, name="investigator", daemon=True).start()
            while True:
                if self.night_due(datetime.now()):
                    self.night()
                self.save(next_night=self.next_night(datetime.now()).isoformat(timespec="seconds"))
                time.sleep(20)
        finally:
            self.stop.set()
            self.save(status="stopped", night_running=False, live_running=False)
            if lock.exists() and lock.read_text().strip() == str(os.getpid()):
                lock.unlink()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for n in ("httpx", "openai", "llm_client", "groq"):
        logging.getLogger(n).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified"); ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-dashboard", action="store_true"); ap.add_argument("--once", action="store_true", help="one pass, then stop")
    ap.add_argument("--live-seconds", type=int, default=LIVE_SECONDS); ap.add_argument("--night", default=NIGHT_TIME)
    a = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    dash = None
    if not a.no_dashboard:
        import socket
        with socket.socket() as s_:
            busy = s_.connect_ex(("127.0.0.1", 8050)) == 0
        if busy:                                   # a dashboard is already open: use it, do not start a second one
            log.info("dashboard already running: http://127.0.0.1:8050")
        else:
            dash = subprocess.Popen([sys.executable, "-m", "cyberia.dashboard"], cwd=str(ROOT))
            log.info("dashboard: http://127.0.0.1:8050 (pid %s)", dash.pid)
    try:
        Agent(a.dataset, not a.no_llm, a.live_seconds, a.night).loop(once=a.once)
    except KeyboardInterrupt:
        log.info("stopped by the user")
    finally:
        if dash:
            dash.terminate()


if __name__ == "__main__":
    main()
