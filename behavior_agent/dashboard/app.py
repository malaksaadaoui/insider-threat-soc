"""CYBERIA SOC dashboard: cases (one per employee), the case page, data collection; the Lab with --demo.

    python -m behavior_agent.dashboard                 # http://127.0.0.1:8050
    python -m behavior_agent.dashboard --port 8060
    python -m behavior_agent.dashboard --demo          # + the Lab (score comparison, simulation ground truth)

It reads the files of the latest pipeline run every time they change. It listens on 127.0.0.1 only (local admin tool).
Every action that changes something (closing a case, asking the AI, starting a run) needs the dashboard's token in the
X-CYBERIA-Token header: the page served by this dashboard has it; a form posted from another web site does not (a custom
header cannot be sent cross-site without the browser asking this server first, and it does not allow that). The token is
CYBERIA_DASHBOARD_TOKEN from .env, or a new random one at every start. CYBERIA_ANALYST (.env) names who closes cases."""
from __future__ import annotations

import os
import secrets
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
import math

from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse as _JSONResponse

from behavior_agent import artifacts
from behavior_agent.dashboard.data import Data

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

    def start(self, llm: bool, module: str = "behavior_agent.pipeline run") -> dict:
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


SESSION_COOKIE = "cyberia_session"
SESSION_HOURS = 8
MAX_FAILURES, LOCK_MINUTES = 5, 5
PUBLIC = ("/login", "/api/login", "/api/logout")            # reachable without signing in or the page token (sign-out is harmless)


def create_app(dataset: str = "unified", demo: bool = False, token: str | None = None, auth: bool = True,
               users_path: Path | None = None) -> FastAPI:
    """auth=False only for tests of the data API; the dashboard always runs with sign-in (users.py accounts)."""
    from behavior_agent.dashboard import users as accounts
    app = FastAPI(title="CYBERIA dashboard", docs_url=None, redoc_url=None, openapi_url=None)
    data = Data(dataset)
    runner = Runner()
    token = token or os.environ.get("CYBERIA_DASHBOARD_TOKEN") or secrets.token_urlsafe(24)
    app.state.token = token
    users_path = users_path or accounts.PATH
    sessions: dict = {}                                   # session id -> {"user", "display", "expires"} (memory: a restart signs everyone out)
    failures: dict = {}                                   # client -> [count, first failure time]
    app.state.sessions = sessions

    def session_of(request: Request) -> dict | None:
        sid = request.cookies.get(SESSION_COOKIE, "")
        s = sessions.get(sid)
        if s and s["expires"] > time.time():
            return s
        sessions.pop(sid, None)
        return None

    @app.middleware("http")
    async def guards(request: Request, call_next):
        path = request.url.path
        if auth and not path.startswith(PUBLIC):
            if session_of(request) is None:
                if path.startswith("/api/") or path.startswith("/static/"):
                    return JSONResponse({"detail": "sign in first"}, status_code=401)
                return Response(status_code=303, headers={"Location": "/login"})
        # every action that changes something also carries the page's token (a second guard against forged requests)
        if request.method not in ("GET", "HEAD", "OPTIONS") and not path.startswith(PUBLIC) and not secrets.compare_digest(
                request.headers.get("x-cyberia-token", ""), token):
            return JSONResponse({"detail": "missing or wrong dashboard token"}, status_code=403)
        resp = await call_next(request)
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        return resp

    @app.get("/login")
    def login_page(request: Request):
        if auth and session_of(request):
            return Response(status_code=303, headers={"Location": "/"})
        html = (STATIC / "login.html").read_text(encoding="utf-8")
        html = html.replace("{{NO_ACCOUNT}}", "" if accounts.load(users_path) else "1")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.post("/api/login")
    async def login(request: Request):
        form = await request.json() if request.headers.get("content-type", "").startswith("application/json") else dict(await request.form())
        name, password = str(form.get("username", "")).strip(), str(form.get("password", ""))
        client = request.client.host if request.client else "?"
        n, t0 = failures.get(client, [0, 0.0])
        if n >= MAX_FAILURES and time.time() - t0 < LOCK_MINUTES * 60:
            return JSONResponse({"detail": f"too many failed attempts: try again in {LOCK_MINUTES} minutes"}, status_code=429)
        known = accounts.load(users_path)
        if not accounts.verify(name, password, known):
            failures[client] = [1, time.time()] if n >= MAX_FAILURES or not n else [n + 1, t0]
            return JSONResponse({"detail": "wrong name or password"}, status_code=401)
        failures.pop(client, None)
        sid = secrets.token_urlsafe(32)
        sessions[sid] = {"user": name, "display": known[name].get("display", name), "expires": time.time() + SESSION_HOURS * 3600,
                         "since": datetime.now().isoformat(timespec="seconds")}
        r = JSONResponse({"ok": True, "user": name})
        r.set_cookie(SESSION_COOKIE, sid, max_age=SESSION_HOURS * 3600, httponly=True, samesite="strict", path="/")
        return r

    @app.post("/api/logout")
    def logout(request: Request):
        sessions.pop(request.cookies.get(SESSION_COOKIE, ""), None)
        r = JSONResponse({"ok": True})
        r.delete_cookie(SESSION_COOKIE, path="/")
        return r

    @app.get("/api/me")
    def me(request: Request):
        s = session_of(request)
        return JSONResponse({"user": s["user"], "display": s["display"], "since": s["since"]} if s else {"user": None})

    def guard(fn, *a, **k):
        try:
            return fn(*a, **k)
        except KeyError as e:
            raise HTTPException(404, f"not found: {e}")
        except FileNotFoundError as e:
            raise HTTPException(503, f"no pipeline results yet: {e}")

    from behavior_agent.dashboard.soc import Soc
    soc = Soc(data)

    version = str(int(max(f.stat().st_mtime for f in STATIC.glob("*"))))       # new file content -> new URLs (no stale cache)

    @app.get("/")
    def index():
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        html = html.replace("{{TOKEN}}", token).replace("{{DEMO}}", "1" if demo else "").replace("{{V}}", version)
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def analyst(request: Request) -> str:
        """Who decides: the signed-in account (recorded with every approval, rejection and closed case)."""
        s = session_of(request)
        return (s["user"] if s else os.environ.get("CYBERIA_ANALYST") or "administrator")[:60]

    # ---- the analyst's view: cases, one case, data collection
    @app.get("/api/cases")
    def cases():
        return JSONResponse(guard(soc.cases))

    @app.get("/api/case/{u}")
    def case(u: str):
        return JSONResponse(guard(soc.case, u, demo))

    @app.post("/api/case/{u}/close")
    def close_case(u: str, request: Request, verdict: str, note: str = ""):
        from behavior_agent.risk.engine import Engine
        try:
            return JSONResponse(Engine(dataset).close_case(u.upper(), verdict, note, analyst(request)))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.post("/api/case/{u}/investigate")
    def investigate_case(u: str):
        # the newest open incident of the employee (plain def: the LLM call runs in a thread)
        c = guard(soc.case, u, False)
        if not c["case"]:
            raise HTTPException(404, f"no open case for {u}")
        return JSONResponse(guard(data.investigate_incident, c["case"]["incidents"][-1]["id"]))

    # ---- Decision Agent (the AI's recommendation) and Response Agent (approved actions only)
    @app.post("/api/case/{u}/recommend")
    def recommend(u: str):
        # ask the AI now (plain def: the LLM call runs in a thread)
        from decision_agent.agent import recommend as rec
        r = guard(rec, dataset, u.upper(), True)
        r.pop("package", None)
        return JSONResponse(r)

    @app.post("/api/recommendation/{rec_id}/approve")
    def approve(rec_id: str, request: Request, actions: str | None = None, note: str = ""):
        from decision_agent.agent import decide
        try:
            ids = [a for a in actions.split(",") if a] if actions is not None else None
            return JSONResponse(decide(dataset, rec_id, True, analyst(request), note, ids))
        except ValueError as e:
            raise HTTPException(409, str(e))
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.post("/api/recommendation/{rec_id}/reject")
    def reject(rec_id: str, request: Request, note: str = ""):
        from decision_agent.agent import decide
        try:
            return JSONResponse(decide(dataset, rec_id, False, analyst(request), note))
        except ValueError as e:
            raise HTTPException(409, str(e))
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.get("/api/collection")
    def collection():
        return JSONResponse(guard(soc.collection))

    # ---- SOC view (static/index.html): overview, employee page, score comparison, incidents, live activity
    @app.get("/api/soc/overview")
    def soc_overview():
        return JSONResponse(guard(soc.overview))

    @app.get("/api/soc/user/{u}")
    def soc_user(u: str, truth: bool = False):
        return JSONResponse(guard(soc.user, u, truth))

    @app.get("/api/soc/compare")
    def soc_compare():
        return JSONResponse(guard(soc.compare))

    @app.get("/api/overview")
    def overview():
        return JSONResponse(guard(data.overview))

    @app.get("/api/user/{user}")
    def user(user: str):
        return JSONResponse(guard(data.user, user))

    @app.get("/api/live")
    def live_feed(limit: int = Query(60, ge=1, le=500), user: str | None = None, source: str | None = None, unusual: bool = False):
        if source and source not in ("authentication", "email", "device", "file", "http"):
            raise HTTPException(400, "source: authentication, email, device, file or http")
        return JSONResponse(guard(data.live_feed, limit, user, source, unusual))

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

    @app.get("/api/phish-status")
    def phish_status():
        """Is the Phish360 inference backend reachable? It powers the Streamlit dashboard
        opened from the 'Phishing' button (API on port 8000, dashboard on port 8501)."""
        import json, urllib.request
        online = False
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                online = json.loads(r.read().decode()).get("status") == "ok"
        except Exception:
            online = False
        return JSONResponse({"online": online, "url": "http://127.0.0.1:8501"})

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
    ap.add_argument("--demo", action="store_true", help="show the Lab: score comparison and the simulation ground truth")
    a = ap.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    print(f"CYBERIA dashboard: http://127.0.0.1:{a.port}" + (" (demo: Lab on)" if a.demo else ""))
    uvicorn.run(create_app(a.dataset, a.demo), host="127.0.0.1", port=a.port, log_level="warning")
