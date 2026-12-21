"""CYBERIA admin dashboard: live view of the Behavior Agent (scores, limits, personal cards, LLM reasoning, every event).

    python -m cyberia.dashboard                 # http://127.0.0.1:8050
    python -m cyberia.dashboard --port 8060

It reads the files of the latest pipeline run every time they change, and can start a new pipeline run. It listens on
127.0.0.1 only (local admin tool, no login)."""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
import math

from fastapi.responses import FileResponse, Response
from fastapi.responses import JSONResponse as _JSONResponse

from cyberia import artifacts
from cyberia.dashboard.data import Data

ROOT = artifacts.ROOT


def _clean(o):
    """NaN / infinity are not JSON: an empty score (an employee with no personal card) becomes null."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):      # numpy numbers
        try:
            return _clean(o.item())
        except Exception:
            return o
    return o


class JSONResponse(_JSONResponse):
    def render(self, content) -> bytes:
        return super().render(_clean(content))
STATIC = Path(__file__).parent / "static"
RUN_LOG = ROOT / "data" / "dashboard_run.log"


class Runner:
    """One pipeline run at a time, started from the dashboard."""

    def __init__(self):
        self.proc = None; self.started = None; self.args = None; self.lock = threading.Lock()

    def start(self, llm: bool, module: str = "cyberia.pipeline run") -> dict:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                raise HTTPException(409, "a pipeline run is already in progress")
            args = [sys.executable, "-m", *module.split()] + ([] if llm else ["--no-llm"])
            RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
            f = open(RUN_LOG, "w", encoding="utf-8")
            self.proc = subprocess.Popen(args, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT,
                                         env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
            self.started, self.args = time.time(), " ".join(args[2:])
            return self.status()

    def status(self) -> dict:
        running = bool(self.proc and self.proc.poll() is None)
        tail = ""
        if RUN_LOG.exists():
            lines = [l for l in RUN_LOG.read_text(encoding="utf-8", errors="replace").splitlines() if "httpx" not in l]
            tail = "\n".join(l[:300] for l in lines[-25:])
        return {"running": running, "exit_code": None if running or not self.proc else self.proc.returncode,
                "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)) if self.started else None,
                "elapsed_s": round(time.time() - self.started) if self.started and running else None, "args": self.args, "log": tail}


def create_app(dataset: str = "unified") -> FastAPI:
    app = FastAPI(title="CYBERIA dashboard")
    data = Data(dataset)
    runner = Runner()

    def guard(fn, *a, **k):
        try:
            return fn(*a, **k)
        except KeyError as e:
            raise HTTPException(404, f"not found: {e}")
        except FileNotFoundError as e:
            raise HTTPException(503, f"no pipeline results yet: {e}")

    from cyberia.dashboard.soc import Soc
    soc = Soc(data)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/classic")
    def classic():
        """The previous dashboard: live feed, event explorer, incident pages (AI investigation, Excel export, close)."""
        return FileResponse(STATIC / "classic.html", headers={"Cache-Control": "no-store"})

    # ---- SOC view (static/index.html): overview, employee case page, score comparison, decisions
    @app.get("/api/soc/overview")
    def soc_overview():
        return JSONResponse(guard(soc.overview))

    @app.get("/api/soc/user/{u}")
    def soc_user(u: str, truth: bool = False):
        return JSONResponse(guard(soc.user, u, truth))

    @app.get("/api/soc/compare")
    def soc_compare():
        return JSONResponse(guard(soc.compare))

    @app.get("/api/soc/cases")
    def soc_cases():
        return JSONResponse(guard(soc.cases))

    @app.get("/api/soc/case/{cid}")
    def soc_case(cid: str):
        return JSONResponse(guard(soc.case, cid))

    @app.get("/api/overview")
    def overview():
        return JSONResponse(guard(data.overview))

    @app.get("/api/user/{user}")
    def user(user: str):
        return JSONResponse(guard(data.user, user))

    @app.get("/api/live")
    def live_feed(limit: int = Query(60, ge=1, le=500), user: str | None = None):
        return JSONResponse(guard(data.live_feed, limit, user))

    @app.get("/api/user/{user}/events")
    def events(user: str, day: str | None = None, module: str | None = None, verdict: str | None = None, q: str | None = None,
               offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=2000), sort: str = "time",
               day_from: str | None = None, day_to: str | None = None):
        return JSONResponse(guard(data.events, user, day, module, verdict, q, offset, limit, sort, day_from, day_to))

    @app.get("/api/event/{module}/{event_id}")
    def event(module: str, event_id: str):
        return JSONResponse(guard(data.event, module, event_id))

    @app.get("/api/event/{module}/{event_id}/explain")
    def explain_event(module: str, event_id: str, force: bool = False):
        # plain def: FastAPI runs it in a thread, so a slow LLM call does not block the dashboard
        return JSONResponse(guard(data.explain_event, module, event_id, force))

    @app.get("/api/risk")
    def risk():
        return JSONResponse(guard(data.risk_states))

    @app.get("/api/user/{u}/risk-timeline")
    def risk_timeline(u: str, days: int = 30):
        return JSONResponse(guard(data.risk_timeline, u, days))

    @app.get("/api/incidents")
    def incidents(status: str | None = None):
        return JSONResponse(guard(data.incidents, status))

    @app.get("/api/incident/{iid}")
    def incident(iid: str):
        return JSONResponse(guard(data.incident, iid))

    @app.get("/api/incident/{iid}/excel")
    def incident_excel(iid: str):
        try:
            body = data.incident_excel(iid)
        except KeyError:
            raise HTTPException(404, "no such incident")
        return Response(body, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": f'attachment; filename="{iid}.xlsx"'})

    @app.post("/api/incident/{iid}/resolve")
    def resolve(iid: str, note: str = ""):
        return JSONResponse(guard(data.resolve_incident, iid, note))

    @app.post("/api/incident/{iid}/investigate")
    def investigate(iid: str):
        # plain def: runs in a thread (the LLM call can take a while)
        return JSONResponse(guard(data.investigate_incident, iid))

    @app.get("/api/system")
    def system():
        return JSONResponse({**guard(data.system), "pipeline": runner.status()})

    @app.post("/api/run")
    def run(llm: bool = True):
        return JSONResponse(runner.start(llm))

    @app.get("/api/run")
    def run_status():
        return JSONResponse(runner.status())

    return app


def main():
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8050); ap.add_argument("--dataset", default="unified")
    a = ap.parse_args()
    print(f"CYBERIA dashboard: http://127.0.0.1:{a.port}")
    uvicorn.run(create_app(a.dataset), host="127.0.0.1", port=a.port, log_level="warning")
