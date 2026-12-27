"""Everything the dashboard shows, read from the files the daily pipeline writes (re-read when they change on disk).

Nothing here scores or decides: the numbers are the pipeline's own (personal_scores.csv, cards.json, _ranking.json,
the risk engine's risk.db). Ground truth of simulated employees (labels file) is only shown when the admin asks for it, and is
never given to the pipeline or the LLM."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent import artifacts, ranking
from behavior_agent.features import describe

ROOT = artifacts.ROOT
SRC = {"authentication": "logon", "email": "email", "device": "USB device", "file": "file", "http": "web", "volume": "daily summary"}
NEEDS_HISTORY = "needs history"


def _raw_line(mod: str, act: str, pl: dict) -> str:
    """One readable line for a raw event, from what the collector sent."""
    if mod == "http":
        return f"{act}: {pl.get('url') or pl.get('domain') or ''}"[:160]
    if mod == "file":
        usb = " → TO USB" if pl.get("to_removable") else (" ← FROM USB" if pl.get("from_removable") else "")
        return f"{act} {pl.get('path', '')}{usb}"[:160]
    if mod == "email":
        to = ", ".join(x for x in [pl.get("to"), pl.get("cc"), pl.get("bcc")] if x)
        att = pl.get("attachment_names") or []
        return f"{act} to {to or '?'}" + (f" (attachments: {', '.join(att) if isinstance(att, list) else att})" if att else "")
    if mod == "device":
        return f"USB {act} {pl.get('drive', '')} {pl.get('volume_name', '') or ''}".strip()
    if mod == "logon":
        return f"{act}" + (f" ({pl.get('logon_type')})" if pl.get("logon_type") else "")
    return act


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


class Data:
    def __init__(self, dataset: str = "unified", path_adapter: str | None = "path_adapter_v1"):
        self.dataset, self.path_adapter = dataset, path_adapter
        self.csv_dir = ROOT / "data" / "pipeline" / dataset
        self.rep_dir = ROOT / "reports" / dataset
        self.raw_db = ROOT / "data" / "raw_events.db"
        self.labels = ROOT / "data" / "pipeline" / "labels" / f"{dataset}_labels.csv"
        self._lock = threading.Lock()
        self._key = None
        self._det_key = None
        self.details = {}
        self._meaning = {}
        self.sources = {}

    # ------------------------------------------------------------------ loading (cached on file times)
    def _files(self):
        return [self.csv_dir / "personal_scores.csv", self.csv_dir / "cards.json", self.rep_dir / "_ranking.json",
                self.rep_dir / "_run_summary.json", self.labels, self.csv_dir / "usual_habits.json",
                self.csv_dir / "data_status.json"]

    def refresh(self) -> None:
        with self._lock:
            rank_p = self.rep_dir / "_ranking.json"
            key = tuple(_mtime(p) for p in self._files())
            day_dir = None
            if rank_p.exists():
                day_dir = self.rep_dir / json.loads(rank_p.read_text(encoding="utf-8"))["through_day"]
                key += tuple(_mtime(f) for f in sorted(day_dir.glob("*.json"))) if day_dir.exists() else ()
            elif (self.rep_dir).exists():
                ds_ = sorted(d for d in self.rep_dir.iterdir() if d.is_dir() and d.name[:2] == "20")
                day_dir = ds_[-1] if ds_ else None
                key += tuple(_mtime(f) for f in sorted(day_dir.glob("*.json"))) if day_dir.exists() else ()
            if key != self._key:
                self._load(day_dir)
                self._key = key
                self._live_key = None
            self._load_live()

    def _load(self, day_dir: Path | None) -> None:
        p = pd.read_csv(self.csv_dir / "personal_scores.csv", dtype={"event_id": str})
        p["provisional"] = p["provisional"].astype(str).str.lower() == "true"
        p["clean_day"] = p["clean_day"].astype(str).str.lower() == "true"
        p["verdict"] = np.where((p["alert"] == 1) & ~p["provisional"], "alert", np.where(p["alert"] == 1, "provisional", "normal"))
        if "scored" in p.columns:                       # no personal card that day -> not scored (cards.has_card)
            p["verdict"] = np.where(p["scored"].astype(str).str.lower() == "true", p["verdict"], "not scored")
        p["timestamp"] = p["timestamp"].astype(str).str[:19].str.replace("T", " ")
        if "explain" not in p.columns:
            p["explain"] = ""
        self.p = p.sort_values(["user", "timestamp"]).reset_index(drop=True)
        self.cards = json.loads((self.csv_dir / "cards.json").read_text(encoding="utf-8")) if (self.csv_dir / "cards.json").exists() else {}
        rf = self.rep_dir / "_ranking.json"
        self.rank = json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else {"through_day": None, "employees": []}
        # the ranking is computed here from the scores file (written early in a run), so new employees and new days
        # appear as soon as they are scored, without waiting for the slow LLM steps at the end of the run
        sc = self.csv_dir / "personal_scores.csv"
        through = max(x for x in [self.rank.get("through_day"), p["day"].max()] if x)
        if rf.exists() and _mtime(sc) > _mtime(rf) + 1:
            through = max(through, time.strftime("%Y-%m-%d", time.localtime(_mtime(sc) - 86400)))
        from behavior_agent import employees
        from behavior_agent.pipeline import generated_users
        users = sorted(p["user"].unique())
        reg = employees.registry(users, generated_users(self.dataset))
        rk = ranking.rank(p, through, users=users)
        self.rank = {**self.rank, "through_day": through,
                     "employees": [{**r, "origin": reg.get(r["user"], {}).get("origin")} for r in rk]}
        rs = self.rep_dir / "_run_summary.json"
        self.run_summary = json.loads(rs.read_text(encoding="utf-8")) if rs.exists() else {}
        cfg = artifacts.load().model_config
        self.thr = {k: round(float(v), 3) for k, v in cfg.get("alert_thresholds_fit", {}).items()}
        self.top_dims = int(cfg.get("top_dims", 3))
        self.points = ranking.day_points(self.p)
        self.truth = self._truth()
        from behavior_agent import evolution
        self.evo = evolution.load_all(self.dataset)
        self.final_ids = set(zip(self.p["module"], self.p["event_id"].astype(str)))
        self._details()

    def _load_live(self) -> None:
        """Live scores change every minute: reloaded on their own, without reloading everything else."""
        lp = self.csv_dir / "live_scores.csv"
        k = _mtime(lp)
        if k == getattr(self, "_live_key", None) and hasattr(self, "live"):
            return
        try:
            lv = pd.read_csv(lp, dtype={"event_id": str, "raw_ids": str}) if lp.exists() else pd.DataFrame()
        except Exception:                                    # being replaced right now: keep the previous one
            return
        if len(lv):
            lv["provisional"] = lv["provisional"].astype(str).str.lower() == "true"
            lv["verdict"] = np.where((lv["alert"] == 1) & ~lv["provisional"], "alert", np.where(lv["alert"] == 1, "provisional", "normal"))
            if "scored" in lv.columns:
                lv["verdict"] = np.where(lv["scored"].astype(str).str.lower() == "true", lv["verdict"], "not scored")
            lv["timestamp"] = lv["timestamp"].astype(str).str[:19].str.replace("T", " ")
            lv = lv[[k_ not in self.final_ids for k_ in zip(lv["module"], lv["event_id"].astype(str))]].reset_index(drop=True)
        self.live = lv
        self.live_by_raw = {}
        if len(lv) and "raw_ids" in lv:
            for i, ids in enumerate(lv["raw_ids"].fillna("")):
                for r in str(ids).split(";"):
                    if r:
                        self.live_by_raw[r] = i
        self._live_key = k

    def _details(self) -> None:
        key = tuple(_mtime(self.csv_dir / f) for f in ("logon.csv", "email.csv", "device.csv", "file.csv", "http.csv"))
        if key == self._det_key:
            return
        from behavior_agent.all_events_page import details
        try:
            self.sources = {}
            self.details = details(self.csv_dir, self.path_adapter, self.sources)
        except Exception as e:                       # details are a help for reading, never block the dashboard
            self.details = {}
            print("event details unavailable:", e)
        self._det_key = key

    def _truth(self) -> dict:
        """Simulated employees only: event ids of attack steps and attack days (from the generator's labels)."""
        if not self.labels.exists():
            return {"events": {}, "days": {}}
        lab = pd.read_csv(self.labels, dtype=str, keep_default_na=False)
        bad = lab[~lab["label"].isin(["normal", ""])]
        from data_agent.export.auto_export import get_local_timezone                       # the pipeline's days are local days
        ts = pd.to_datetime(bad["ts_utc"], utc=True, format="ISO8601").dt.tz_convert(get_local_timezone())
        bad = bad.assign(day=ts.dt.strftime("%Y-%m-%d"))
        ev = {r.id: f"{r.label} · {r.scenario}" for r in bad.itertuples()}
        days = {}
        for (u, d), g in bad.groupby(["user", "day"]):
            days.setdefault(u, {})[d] = sorted(set(g["scenario"]))
        return {"events": ev, "days": days}

    def meaning(self, f: str) -> str:
        if f not in self._meaning:
            self._meaning[f] = describe(f)
        return self._meaning[f]

    # ------------------------------------------------------------------ helpers
    def _limits(self) -> dict:
        return {"review": ranking.REVIEW, "investigate": ranking.INVESTIGATE}

    def score_history(self, user: str) -> list[dict]:
        """The ranking score of every day (same formula as ranking.rank: decayed points of the last 28 days)."""
        pts = self.points[self.points["user"] == user]
        if pts.empty:
            return []
        P = dict(zip(pts["day"], pts["points"]))
        d0, d1 = pd.Timestamp(pts["day"].min()), pd.Timestamp(self.rank["through_day"])
        out = []
        for d in pd.date_range(d0, d1):
            s = 0.0
            for k in range(ranking.WINDOW_DAYS):
                x = (d - pd.Timedelta(days=k)).strftime("%Y-%m-%d")
                if x in P:
                    s += P[x] * 0.5 ** (k / ranking.HALF_LIFE_DAYS)
            out.append({"day": d.strftime("%Y-%m-%d"), "score": round(s, 2), "points": float(P.get(d.strftime("%Y-%m-%d"), 0.0))})
        return out

    def event_row(self, r) -> dict:
        def num(name, nd=3, default=0.0):              # live rows (today) do not have every column: empty -> default
            v = getattr(r, name, default)
            try:
                v = float(v)
            except (TypeError, ValueError):
                return default
            return default if v != v else round(v, nd)
        txt = lambda name, default="": (lambda v: v if isinstance(v, str) else default)(getattr(r, name, default))
        blank = r.verdict == "not scored"              # no personal card that day: no score numbers at all
        sc = lambda name, nd=3: None if blank else num(name, nd)
        return {"time": r.timestamp, "day": r.day, "module": r.module, "source": SRC.get(r.module, r.module), "event_id": str(r.event_id),
                "what": self.details.get((r.module, str(r.event_id))) or txt("what", r.module),
                "surprise": sc("surprise"), "limit": self.thr.get(r.module), "generic": sc("base_surprise"),
                "generic_verdict": "alert" if num("base_alert", 0) == 1 else "normal",
                "risk": sc("event_risk", 5), "verdict": r.verdict, "top": txt("top_feature"), "top_meaning": self.meaning(txt("top_feature")),
                "history_days": int(num("history_days", 0)), "card": txt("card_source"),
                "status": getattr(r, "status", "final") if isinstance(getattr(r, "status", "final"), str) else "final",
                "truth": self._truth_of(r.module, str(r.event_id))}

    def _truth_of(self, module: str, eid: str) -> str:
        t = self.truth["events"]
        if eid in t:
            return t[eid]
        hit = sorted({t[i] for i in self.sources.get((module, eid), []) if i in t})
        return "; ".join(hit)

    # ------------------------------------------------------------------ API payloads
    def overview(self) -> dict:
        self.refresh()
        emps = []
        for r in self.rank["employees"]:
            u = r["user"]; g = self.p[self.p["user"] == u]; real = g[g["module"] != "volume"]
            emps.append({"user": u, "rank": r["rank"], "score": r["score"], "priority": r["priority"], "origin": r.get("origin"),
                         "first": real["timestamp"].min() if len(real) else "", "last": real["timestamp"].max() if len(real) else "",
                         "active_days": int(real["day"].nunique()), "events": int(len(g)),
                         "alerts": int((g["verdict"] == "alert").sum()), "provisional": int((g["verdict"] == "provisional").sum()),
                         "today_alerts": int(((g["verdict"] == "alert") & (g["day"] == self.rank["through_day"])).sum()),
                         "clean_days": (self.cards.get(u) or {}).get("clean_days_used", 0),
                         "data_problem": self._data_problem(u),
                         "live_events": int((self.live["user"] == u).sum()) if len(self.live) else 0,
                         "live_alerts": int(((self.live["user"] == u) & (self.live["verdict"] == "alert")).sum()) if len(self.live) else 0,
                         "trend": [h["score"] for h in self.score_history(u)][-28:],
                         "truth_days": len(self.truth["days"].get(u, {}))})
        return {"through": self.rank["through_day"], "dataset": self.dataset, "employees": emps, "limits": self._limits(),
                "thresholds": self.thr, "versions": self.rank.get("versions", {}), "policy": self.rank.get("policy", {}),
                "run": {k: self.run_summary.get(k) for k in ("started", "seconds", "through_day", "tokens_by_module", "personal_scores")},
                "n_events": int(len(self.p)), "n_alerts": int((self.p["verdict"] == "alert").sum()),
                "has_truth": bool(self.truth["events"]), "agent": self.agent_state(),
                "live_day": (self.live["day"].max() if len(self.live) else None)}

    def user(self, u: str) -> dict:
        self.refresh()
        u = u.upper()
        g = self.p[self.p["user"] == u]
        if g.empty:
            raise KeyError(u)
        r = next((x for x in self.rank["employees"] if x["user"] == u), {})
        real = g[g["module"] != "volume"]
        c = self.cards.get(u) or {}
        days = []
        pts = self.points[self.points["user"] == u].set_index("day")
        for d, x in g.groupby("day"):
            days.append({"day": d, "events": int(len(x)), "alerts": int((x["verdict"] == "alert").sum()),
                         "provisional": int((x["verdict"] == "provisional").sum()), "clean": bool(x["clean_day"].iloc[0]),
                         "max_surprise_ratio": round(float((x["surprise"] / x["module"].map(self.thr)).max()), 3),
                         "points": float(pts["points"].get(d, 0.0)) if d in pts.index else 0.0,
                         "volume_alert": bool(pts["volume_alert"].get(d, False)) if d in pts.index else False,
                         "burst": bool(pts["burst"].get(d, False)) if d in pts.index else False,
                         "by_source": x.groupby("module").size().to_dict(),
                         "truth": self.truth["days"].get(u, {}).get(d, [])})
        per_src = []
        for m, x in g.groupby("module"):
            per_src.append({"module": m, "source": SRC.get(m, m), "events": int(len(x)), "alerts": int((x["verdict"] == "alert").sum()),
                            "limit": self.thr.get(m), "median": round(float(x["surprise"].median()), 2),
                            "p95": round(float(x["surprise"].quantile(0.95)), 2), "max": round(float(x["surprise"].max()), 2)})
        sel = g[g["verdict"].isin(["alert", "provisional"])]
        return {"user": u, "rank": r.get("rank"), "score": r.get("score"), "priority": r.get("priority"), "origin": r.get("origin"),
                "window": r.get("window"), "top_days": r.get("top_days", []), "limits": self._limits(), "thresholds": self.thr,
                "first": real["timestamp"].min() if len(real) else "", "last": real["timestamp"].max() if len(real) else "",
                "active_days": int(real["day"].nunique()), "n": int(len(g)),
                "card": c, "days": days, "sources": per_src, "history": self.score_history(u),
                "alerts": [self.event_row(x) for x in sel.itertuples()],
                "risk": self.user_risk(u),
                "agent": self.agent_state(),
                "habits": self.evo["habits"].get(u), "data_status": self.evo["status"].get(u), "data_problem": self._data_problem(u),
                "live": [self.event_row(x) for x in self.live[self.live["user"] == u].itertuples()] if len(self.live) else [],
                "truth_days": self.truth["days"].get(u, {})}

    def _data_problem(self, u: str) -> str | None:
        st = self.evo["status"].get(u) or {}
        why = []
        if st.get("missing"):
            why.append("not collected: " + ", ".join(st["missing"]))
        if st.get("silent"):
            why.append("quiet longer than ever before: " + ", ".join(st["silent"]))
        if st.get("no_activity_longer_than_ever"):
            why.append(f"no activity for {st.get('days_without_any_activity')} days (longest break before: {st.get('longest_break_before_days')})")
        return "; ".join(why) or None

    def agent_state(self) -> dict:
        from behavior_agent import service
        st = service.read_state(self.dataset)
        lock = service.lock_path(self.dataset)
        pid = int(st.get("pid") or 0)
        now = time.time()
        if getattr(self, "_alive_cache", (None, 0, False))[:2] != (pid, int(now // 5)):   # ask Windows at most every 5 s
            self._alive_cache = (pid, int(now // 5), bool(pid) and service._alive(pid))
        alive = self._alive_cache[2]
        # closing the agent's terminal kills it without cleaning up: the lock file stays, so the process is checked too
        st["running"] = bool(lock.exists() and st.get("status") != "stopped" and alive)
        if not alive and st.get("status") not in (None, "stopped"):
            st["status"] = "stopped (its window was closed)"
        return st

    def events(self, u: str, day: str | None, module: str | None, verdict: str | None, q: str | None,
               offset: int = 0, limit: int = 200, sort: str = "time", day_from: str | None = None,
               day_to: str | None = None) -> dict:
        """Events of one employee, filtered. sort: time (oldest first), recent (newest first), surprise (most surprising
        first, as a share of the limit of the event's source). Also counts of the whole selection (not only the page)."""
        self.refresh()
        g = self.p[self.p["user"] == u.upper()]
        if len(self.live):
            g = pd.concat([g.assign(status="final"), self.live[self.live["user"] == u.upper()]], ignore_index=True).sort_values("timestamp")
        if day:
            g = g[g["day"] == day]
        if day_from:
            g = g[g["day"] >= day_from]
        if day_to:
            g = g[g["day"] <= day_to]
        if module:
            g = g[g["module"] == module]
        if verdict == "alerts":
            g = g[g["verdict"].isin(["alert", "provisional"])]
        elif verdict:
            g = g[g["verdict"] == verdict]
        rows = [self.event_row(x) for x in g.itertuples()]
        if q:
            ql = q.lower()
            rows = [x for x in rows if ql in (x["what"] + " " + x["top"] + " " + x["top_meaning"]).lower()]
        if sort == "recent":
            rows = rows[::-1]
        elif sort == "surprise":                       # events without a score are not "suspicious"
            rows = sorted([x for x in rows if x["surprise"] is not None],
                          key=lambda x: -(x["surprise"] / x["limit"] if x["limit"] else x["surprise"]))
        by_src, by_day = {}, {}
        for x in rows:
            k = by_src.setdefault(x["module"], {"module": x["module"], "source": x["source"], "events": 0, "alerts": 0, "provisional": 0})
            k["events"] += 1; k["alerts"] += x["verdict"] == "alert"; k["provisional"] += x["verdict"] == "provisional"
            d = by_day.setdefault(x["day"], {"day": x["day"], "events": 0, "alerts": 0})
            d["events"] += 1; d["alerts"] += x["verdict"] == "alert"
        return {"total": len(rows), "rows": rows[offset:offset + limit],
                "alerts": sum(v["alerts"] for v in by_src.values()), "provisional": sum(v["provisional"] for v in by_src.values()),
                "live": sum(x["status"] == "live" for x in rows),
                "by_source": sorted(by_src.values(), key=lambda v: -v["events"]), "by_day": [by_day[k] for k in sorted(by_day)]}

    def event(self, module: str, event_id: str) -> dict:
        """One event, with the surprise calculation step by step."""
        self.refresh()
        g = self.p[(self.p["module"] == module) & (self.p["event_id"].astype(str) == str(event_id))]
        if g.empty and len(self.live):                 # an event of today, scored live (not final yet)
            g = self.live[(self.live["module"] == module) & (self.live["event_id"].astype(str) == str(event_id))]
        if g.empty:
            raise KeyError(event_id)
        r = next(g.itertuples())
        row = self.event_row(r)
        inputs = []
        if r.explain and str(r.explain) != "nan":
            for name, err, rul, gen, val in json.loads(r.explain):
                inputs.append({"input": name, "meaning": self.meaning(name), "error": err, "ruler": rul, "generic_ruler": gen,
                               "ratio": round(err / rul, 2) if rul else None, "value": val,
                               "generic_value": round(float(np.log1p(err / gen)), 3) if gen else None})
        top = inputs[: self.top_dims]
        u = r.user
        ctx = self.p[(self.p["user"] == u) & (self.p["timestamp"] < r.timestamp)].tail(5)
        def n(name):
            try:
                v = float(getattr(r, name, 0))
                return 0 if v != v else int(v)
            except (TypeError, ValueError):
                return 0
        out = {**row, "user": u, "inputs": inputs, "top_k": self.top_dims,
                "calc": {"values": [i["value"] for i in top], "mean": round(float(np.mean([max(0, i["value"]) for i in top])), 3) if top else None},
                "card_info": {"source": row["card"], "own_events": n("card_events"),
                              "group_events": n("group_events"), "clean_days": n("card_days")},
                "provisional_reason": (f"{u} had {row['history_days']} days of history (< 30) and the main input "
                                       f"'{r.top_feature}' compares with the past" if r.verdict == "provisional" else ""),
                "previous": [self.event_row(x) for x in ctx.itertuples()]}
        out["about"] = self.event_pack(out)["employee"]
        return out

    def event_pack(self, e: dict) -> dict:
        """What the LLM may see about one alert (built by code; never the origin or any ground truth)."""
        u = e["user"]
        g = self.p[self.p["user"] == u]
        if len(self.live):
            g = pd.concat([g, self.live[self.live["user"] == u]], ignore_index=True)
        real = g[g["module"] != "volume"]
        r = next((x for x in self.rank["employees"] if x["user"] == u), {})
        st = self.evo["status"].get(u) or {}
        day = g[g["day"] == e["day"]]
        pts = self.points[(self.points["user"] == u) & (self.points["day"] == e["day"])]
        c = self.cards.get(u) or {}
        own = ((c.get("modules") or {}).get(e["module"]) or {}).get("own_events", 0)
        cd = int(c.get("clean_days_used") or 0)
        card = (f"yes: learnt from {cd} clean days of their own ({own} of their {e['source']} events)" if cd and own
                else f"not yet for {e['source']} events: compared with other employees" if cd
                else "not yet: no clean day of their own yet, so the model compares them with an unknown new employee")
        prev = g[g["timestamp"] < e["time"]].sort_values("timestamp").tail(5)
        return {
            "event": {"employee": u, "source": e["source"], "time": e["time"], "what": e["what"],
                      "surprise": e["surprise"], "limit_of_source": e["limit"], "verdict": e["verdict"],
                      "scored": "live, during the day (final score tonight)" if e.get("status") == "live" else "final"},
            "most_unexpected": [{"what": i["meaning"] or i["input"], "times_more_than_usual": i["ratio"]}
                                for i in e["inputs"][: e["top_k"]]],
            "employee": {"first_seen": str(real["timestamp"].min())[:10] if len(real) else None,
                         "days_with_activity": int(real["day"].nunique()),
                         "days_of_history_at_this_event": e.get("history_days"),
                         "personal_card": card,
                         "attention_priority": r.get("priority"),
                         # last night's list, minus the sources that have sent events since
                         "sources_not_collected_on_this_computer": [s for s in st.get("missing") or []
                                                                    if s not in {SRC.get(m, m) for m in g["module"].unique()}]},
            "same_day": {"events": int(len(day)), "alerts": int((day["verdict"] == "alert").sum()),
                         "day_score_points": float(pts["points"].iloc[0]) if len(pts) else 0.0},
            "events_just_before": [{"time": x["time"], "source": x["source"], "what": x["what"], "verdict": x["verdict"]}
                                   for x in map(self.event_row, prev.itertuples())],
            "risk_now": self.user_risk(u, with_incidents=False)}

    def explain_event(self, module: str, event_id: str, force: bool = False) -> dict:
        """LLM explanation of a red event (alert only), remembered until its evidence changes."""
        e = self.event(module, event_id)
        if e["verdict"] != "alert":
            return {"status": "not an alert", "error": "explanations are only made for red events (alerts)"}
        from behavior_agent import event_explain
        return event_explain.explain(self.dataset, f"{module}:{event_id}", self.event_pack(e), force=force)

    # ------------------------------------------------------------------ risk engine (behavior_agent/risk/), read-only here
    def _risk(self):
        from behavior_agent.risk import store as rstore
        p = rstore.path(self.dataset)
        return rstore.connect(p, readonly=True) if p.exists() else None

    def risk_states(self) -> dict:
        """Risk of every employee NOW (decayed to this moment), its state and open incidents."""
        from behavior_agent.risk import engine as reng, policy as rpol
        con = self._risk()
        if con is None:
            return {"users": {}, "policy": None}
        pol = rpol.load(self.dataset)
        try:
            users = [r[0] for r in con.execute("SELECT DISTINCT user FROM scored_events")]
            open_n = dict(con.execute("SELECT user, COUNT(*) FROM incidents WHERE status='open' GROUP BY user").fetchall())
            since = (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
            peak = dict(con.execute("SELECT user, MAX(score_after) FROM risk_log WHERE at >= ? GROUP BY user", (since,)).fetchall())
            out = {}
            for u in users:
                s = reng.snapshot(con, u, pol)
                out[u] = {"state": s["state"], "long": round(s["long"], 2), "short": round(s["short"], 2), "open_incidents": open_n.get(u, 0),
                          "score": s["score"], "alert": s["alert"], "peak_30d": max(int(peak.get(u) or 0), s["score"])}
        finally:
            con.close()
        from behavior_agent.risk.trigger import ALERT_AT
        return {"users": out, "alert_at": ALERT_AT,
                "policy": {"clocks": pol["clocks"], "trigger": pol["trigger"], "calibrated": pol.get("calibrated")}}

    def _finding(self, con, iid: str) -> dict | None:
        r = con.execute("SELECT * FROM findings WHERE incident_id=? ORDER BY id DESC LIMIT 1", (iid,)).fetchone()
        return {**json.loads(r["body"]), "status": r["status"], "written": r["written"], "source": r["source"]} if r else None

    def incidents(self, status: str | None = None) -> dict:
        self.refresh()
        from behavior_agent.risk import engine as reng, policy as rpol
        con = self._risk()
        if con is None:
            return {"incidents": [], "open": 0}
        pol = rpol.load(self.dataset)
        try:
            q = "SELECT * FROM incidents" + (" WHERE status=?" if status else "") + " ORDER BY status='open' DESC, last_evidence_at DESC"
            rows = con.execute(q, (status,) if status else ()).fetchall()
            snaps, out = {}, []
            for r in rows:
                u = r["user"]
                if u not in snaps:
                    snaps[u] = reng.snapshot(con, u, pol)
                f = self._finding(con, r["id"])
                pk = con.execute("SELECT MAX(score_after) FROM risk_log WHERE user=? AND at >= ? AND at <= ?",
                                 (u, r["opened_at"], r["last_evidence_at"] or r["opened_at"])).fetchone()[0]
                out.append({**{k: r[k] for k in r.keys()}, "modules": json.loads(r["modules"] or "[]"),
                            "sources": [SRC.get(m, m) for m in json.loads(r["modules"] or "[]")],
                            "risk_now": {"long": round(snaps[u]["long"], 2), "short": round(snaps[u]["short"], 2), "state": snaps[u]["state"],
                                         "score": snaps[u]["score"]}, "peak_score": int(pk or 0),
                            "finding": ({"most_likely": f.get("most_likely"), "summary": f.get("summary"), "written": f["written"]}
                                        if f and f["status"] == "explained" else None),
                            "truth_days": [d for d in self.truth["days"].get(u, {}) if r["opened_at"][:10] <= d <= (r["last_evidence_at"] or "")[:10]]})
            n_open = sum(1 for r in rows if r["status"] == "open") if not status or status == "open" else \
                con.execute("SELECT COUNT(*) FROM incidents WHERE status='open'").fetchone()[0]
        finally:
            con.close()
        return {"incidents": out, "open": n_open, "now": time.time()}

    def incident(self, iid: str) -> dict:
        self.refresh()
        from behavior_agent.risk import engine as reng, policy as rpol
        con = self._risk()
        if con is None:
            raise KeyError(iid)
        pol = rpol.load(self.dataset)
        try:
            r = con.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
            if r is None:
                raise KeyError(iid)
            u = r["user"]
            ev = []
            for e in con.execute("SELECT * FROM incident_evidence WHERE incident_id=? ORDER BY at", (iid,)):
                ev.append({**{k: e[k] for k in e.keys()}, "source": SRC.get(e["module"], e["module"]), "limit": self.thr.get(e["module"]),
                           "meaning": self.meaning(e["top_feature"] or ""), "rarity_1_in": int(round(1 / max(e["rarity"] or 1, 1e-9))),
                           "truth": self._truth_of(e["module"], e["event_id"])})
            t0 = (pd.Timestamp(r["opened_at"]) - pd.Timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
            curve = [{"at": x["at"], "long": x["long_after"], "short": x["short_after"], "score": x["score_after"], "state": x["state_after"], "kind": x["kind"],
                      "incident": x["incident_id"], "reason": x["reason"], "module": x["module"], "event_id": x["event_id"],
                      "contribution": x["contribution"]}
                     for x in con.execute("SELECT * FROM risk_log WHERE user=? AND at >= ? AND long_after IS NOT NULL ORDER BY at, id", (u, t0))]
            snap = reng.snapshot(con, u, pol)
            finds = [{**json.loads(f["body"]), "status": f["status"], "written": f["written"], "source": f["source"]}
                     for f in con.execute("SELECT * FROM findings WHERE incident_id=? ORDER BY id DESC", (iid,))]
            others = [dict(x) for x in con.execute("SELECT id, status, opened_at, trigger FROM incidents WHERE user=? AND id<>? ORDER BY opened_at", (u, iid))]
            t_from = (pd.Timestamp(ev[0]["at"] if ev else r["opened_at"]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
            steps = self._timeline(con, u, t_from, r["last_evidence_at"] or r["opened_at"], {(e["module"], e["event_id"]) for e in ev})
        finally:
            con.close()
        return {**{k: r[k] for k in r.keys()}, "modules": json.loads(r["modules"] or "[]"),
                "sources": [SRC.get(m, m) for m in json.loads(r["modules"] or "[]")], "evidence": ev, "curve": curve,
                "risk_now": {"long": round(snap["long"], 2), "short": round(snap["short"], 2), "state": snap["state"], "score": snap["score"]},
                "timeline": steps, "alert_at": self._alert_at(),
                "policy": {"trigger": pol["trigger"], "clocks": pol["clocks"]}, "findings": finds, "other_incidents": others,
                "truth_days": self.truth["days"].get(u, {})}

    def incident_excel(self, iid: str) -> bytes:
        """Excel file of one incident for the administrator: summary + suspicious period + what the AI found, the red
        events of the incident, and every event of the employee during the suspicious period. The period is the time
        from the first to the last red event of the incident (from the evidence, not from any label)."""
        import io
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
        x = self.incident(iid)
        ev = x["evidence"]
        start = ev[0]["at"] if ev else x["opened_at"]
        end = ev[-1]["at"] if ev else (x["last_evidence_at"] or x["opened_at"])
        days = (pd.Timestamp(end[:10]) - pd.Timestamp(start[:10])).days + 1
        allev = self.events(x["user"], None, None, None, None, limit=10**7, day_from=start[:10], day_to=end[:10])["rows"]
        in_inc = {(e["module"], str(e["event_id"])) for e in ev}
        f = next((y for y in x["findings"] if y.get("status") == "explained"), None)
        after = {(t["module"], t["event_id"]): t["score_after"] for t in x["timeline"]}

        wb = Workbook()
        bold, head = Font(bold=True), PatternFill("solid", fgColor="DDE3EA")
        red = PatternFill("solid", fgColor="F8D7D7")

        ws = wb.active; ws.title = "Summary"
        rows = [("Incident", x["id"]), ("Employee", x["user"]), ("Status", x["status"]), ("Opened", x["opened_at"]),
                ("Why it opened", {"A": "A: one very rare and reliable red event", "B": "B: the risk built up over days (slow clock)",
                                  "C": "C: linked red events from 2 or more sources in a short time"}.get(x.get("trigger") or "", x.get("trigger") or "")), ("Suspicious period: from", start), ("Suspicious period: to", end),
                ("Suspicious period: days", days), ("Sources", ", ".join(x["sources"])),
                ("Red events in the incident", len(ev)), ("All events in the period", len(allev)),
                ("Risk score now (0-100, incident at 90)", x["risk_now"]["score"]),
                ("Risk now (slow clock)", x["risk_now"]["long"]), ("Risk now (fast clock)", x["risk_now"]["short"]),
                ("State now", x["risk_now"]["state"]),
                ("Note", "The period comes from the red events of this incident. It is not a proof of bad intent.")]
        if x.get("resolved_at"):
            rows += [("Closed", x["resolved_at"]), ("Closing note", x.get("resolution") or "")]
        rows.append(("", ""))
        if f:
            rows += [("WHAT THE AI FOUND", ""), ("Written", f.get("written", "")), ("Most likely", f.get("most_likely", "")),
                     ("Summary", f.get("summary", ""))]
            def items(v):                              # the LLM sometimes joins its list into one string '..","..'
                out = []
                for o in v or []:
                    out += [t.strip().strip('"') for t in str(o).split('","')]
                return [t for t in out if t]
            rows += [("Observation", o) for o in items(f.get("observations"))]
            rows += [("How events are linked", o) for o in items(f.get("relationships"))]
            rows.append(("Compared with normal", f.get("compared_with_normal", "")))
            rows += [("Hypothesis (" + ("innocent" if h.get("innocent") else "not innocent") + ")", h.get("hypothesis", ""))
                     for h in f.get("hypotheses") or []]
            rows += [("Next step", o) for o in items(f.get("next_steps"))]
        else:
            rows.append(("WHAT THE AI FOUND", "No AI finding yet (press 'Ask the AI' on the incident page)."))
        for r in rows:
            ws.append(list(r))
        for c in ws["A"]:
            c.font = bold
        ws.column_dimensions["A"].width = 34; ws.column_dimensions["B"].width = 110
        for row in ws.iter_rows():
            row[1].alignment = Alignment(wrap_text=True, vertical="top")

        def sheet(title, cols, data, mark=None):
            w = wb.create_sheet(title)
            w.append([c[0] for c in cols])
            for c in w[1]:
                c.font, c.fill = bold, head
            for d in data:
                w.append([c[1](d) for c in cols])
                if mark and mark(d):
                    for c in w[w.max_row]:
                        c.fill = red
            for i, c in enumerate(cols, 1):
                w.column_dimensions[get_column_letter(i)].width = c[2]
            w.freeze_panes = "A2"; w.auto_filter.ref = w.dimensions

        pct = lambda s, l: round(100 * s / l) if (l and s is not None) else None
        sheet("Red events (incident)", [
            ("Time", lambda e: e["at"], 20), ("Source", lambda e: e["source"], 14), ("What happened", lambda e: e.get("what") or "", 70),
            ("Score", lambda e: round(e["surprise"] or 0, 3), 8), ("Alert line", lambda e: e["limit"], 10),
            ("% of the alert line", lambda e: pct(e["surprise"] or 0, e["limit"]), 12), ("Rarity (1 in N)", lambda e: e["rarity_1_in"], 14),
            ("Most unusual", lambda e: e["meaning"] or e.get("top_feature") or "", 40), ("Weight in risk", lambda e: round(e["contribution"] or 0, 3), 12),
            ("Risk score after (0-100)", lambda e: after.get((e["module"], e["event_id"])), 14),
            ("Trust", lambda e: e.get("reliability"), 8), ("Why added", lambda e: e.get("why") or "", 40),
            ("Later note", lambda e: e.get("later_note") or "", 30), ("Event id", lambda e: e["event_id"], 20)], ev)
        sheet("All events in period", [
            ("Time", lambda e: e["time"], 20), ("Source", lambda e: e["source"], 14), ("What happened", lambda e: e["what"], 70),
            ("Score", lambda e: e["surprise"], 8), ("Alert line", lambda e: e["limit"], 10),
            ("% of the alert line", lambda e: pct(e["surprise"], e["limit"]), 12), ("Result", lambda e: e["verdict"], 12),
            ("In this incident", lambda e: "yes" if (e["module"], e["event_id"]) in in_inc else "", 10),
            ("Most unusual", lambda e: e["top_meaning"] or e["top"], 40), ("Scored", lambda e: e["status"], 8),
            ("Event id", lambda e: e["event_id"], 20)], allev, mark=lambda e: (e["module"], e["event_id"]) in in_inc)
        buf = io.BytesIO(); wb.save(buf)
        return buf.getvalue()

    def user_risk(self, u: str, with_incidents: bool = True) -> dict:
        """The employee's risk now and their incidents (read from risk.db)."""
        from behavior_agent.risk import engine as reng, policy as rpol
        con = self._risk()
        if con is None:
            return {}
        try:
            s_ = reng.snapshot(con, u, rpol.load(self.dataset))
            out = {"state": s_["state"], "long": round(s_["long"], 2), "short": round(s_["short"], 2), "score": s_["score"],
                   "alert": s_["alert"], "alert_at": self._alert_at()}
            if with_incidents:
                out["incidents"] = [dict(x) for x in con.execute(
                    "SELECT id, status, trigger, opened_at, last_evidence_at, n_evidence FROM incidents WHERE user=? ORDER BY opened_at DESC", (u,))]
            else:
                out["open_incidents"] = con.execute("SELECT COUNT(*) FROM incidents WHERE user=? AND status='open'", (u,)).fetchone()[0]
        finally:
            con.close()
        return out

    @staticmethod
    def _alert_at() -> int:
        from behavior_agent.risk.trigger import ALERT_AT
        return ALERT_AT

    def _timeline(self, con, u: str, t_from: str | None, t_to: str | None, in_incident: set | None = None, limit: int = 400) -> list[dict]:
        """How the 0-100 risk score built up: every red event (and every score that went below the limit) in time order,
        with the score before and after it, and how many ordinary events happened in between (they add nothing)."""
        q = "SELECT * FROM risk_log WHERE user=? AND score_after IS NOT NULL"
        a: list = [u]
        if t_from:
            q += " AND at >= ?"; a.append(t_from)
        if t_to:
            q += " AND at <= ?"; a.append(t_to)
        rows = con.execute(q + " ORDER BY at, id", a).fetchall()[-limit:]
        se = {}
        if rows:
            for x in con.execute("SELECT module, event_id, what, surprise, top_feature, status FROM scored_events WHERE user=? AND t >= ?",
                                 (u, rows[0]["at"] and pd.Timestamp(rows[0]["at"]).timestamp() - 86400 * 2)):
                se[(x["module"], x["event_id"])] = x
        ts = np.sort(pd.to_datetime(pd.concat([self.p.loc[self.p["user"] == u, "timestamp"],
                                               self.live.loc[self.live["user"] == u, "timestamp"] if len(self.live) else pd.Series(dtype=object)]),
                                    errors="coerce").dropna().values)
        out, prev_at = [], None
        for x in rows:
            k = (x["module"], x["event_id"])
            e = se.get(k)
            at = pd.Timestamp(x["at"])
            between = int(np.searchsorted(ts, at.to_datetime64(), "left") - np.searchsorted(ts, prev_at.to_datetime64(), "right")) if prev_at is not None else None
            out.append({"at": x["at"], "module": x["module"], "source": SRC.get(x["module"], x["module"]), "event_id": x["event_id"],
                        "what": (e["what"] if e else None) or self.details.get(k) or x["module"],
                        "surprise": round(e["surprise"], 3) if e else None, "limit": self.thr.get(x["module"]),
                        "most_unusual": self.meaning(e["top_feature"] or "") if e else "",
                        "kind": x["kind"], "added": x["contribution"], "score_before": x["score_before"], "score_after": x["score_after"],
                        "state": x["state_after"], "incident": x["incident_id"], "reason": x["reason"],
                        "in_this_incident": bool(in_incident and k in in_incident), "ordinary_before": max(between, 0) if between is not None else None})
            prev_at = at
        return out

    def risk_timeline(self, u: str, days: int = 30) -> dict:
        """The employee's risk score, step by step, over the last `days` days (for the employee page)."""
        self.refresh()
        from behavior_agent.risk import engine as reng, policy as rpol
        con = self._risk()
        if con is None:
            return {"steps": [], "now": None}
        try:
            u = u.upper()
            t_from = (pd.Timestamp.now() - pd.Timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
            steps = self._timeline(con, u, t_from, None)
            snap = reng.snapshot(con, u, rpol.load(self.dataset))
        finally:
            con.close()
        return {"steps": steps, "now": {"score": snap["score"], "state": snap["state"], "alert": snap["alert"]},
                "alert_at": self._alert_at(), "days": days}

    def resolve_incident(self, iid: str, note: str) -> dict:
        from behavior_agent.risk.engine import Engine
        return Engine(self.dataset).resolve(iid, note)

    def investigate_incident(self, iid: str) -> dict:
        from behavior_agent import investigate
        return investigate.investigate(self.dataset, iid)

    def live_feed(self, limit: int = 60, user: str | None = None, source: str | None = None, unusual: bool = False) -> dict:
        """The newest events received from the Data Agent (raw store), each with its score when it has one:
        live (scored during the day), final (scored at the night close), or waiting for the next live pass.
        Filters: user, source (authentication, email, device, file, http) and unusual (red events only). They are applied
        while reading the store, newest first, until `limit` events match (at most MAX_SCAN events are read)."""
        self.refresh()
        from data_agent.export.auto_export import get_local_timezone
        modality = {"authentication": "logon"}.get(source, source) if source else None
        rows, users, scanned, today_n = [], [], 0, 0
        tz = get_local_timezone()
        final_by_raw = {}
        for (m, tok), ids in self.sources.items():                # web hours group several raw events
            for r in ids:
                final_by_raw[r] = (m, tok)
        if self.raw_db.exists():
            con = sqlite3.connect(f"file:{self.raw_db}?mode=ro", uri=True, timeout=5)
            try:
                q = "SELECT event_id, modality, host, user, ts_utc, activity, payload, received_at FROM raw_events"
                cond, args = [], []
                if user:
                    cond.append("upper(user) = ?"); args.append(user.upper())
                if modality:
                    cond.append("modality = ?"); args.append(modality)
                q += (" WHERE " + " AND ".join(cond) if cond else "") + " ORDER BY received_at DESC, ts_utc DESC LIMIT ? OFFSET ?"
                batch = max(int(limit), 500) if unusual else int(limit)
                while len(rows) < limit and scanned < self.MAX_SCAN:
                    raw = con.execute(q, args + [batch, scanned]).fetchall()
                    scanned += len(raw)
                    for r in raw:
                        if unusual and self._verdict_of(r[0], r[1], final_by_raw) != "alert":
                            continue                       # cheap check first: the full row only for the events shown
                        rows.append(self._live_row(r, tz, final_by_raw))
                        if len(rows) >= limit:
                            break
                    if len(raw) < batch or not unusual:
                        break
                users = [u for (u,) in con.execute("SELECT DISTINCT upper(user) FROM raw_events ORDER BY 1")]
                today_n = con.execute("SELECT COUNT(*) FROM raw_events WHERE received_at >= ?", (time.mktime(time.localtime()[:3] + (0, 0, 0, 0, 0, -1)),)).fetchone()[0]
            finally:
                con.close()
        st = self.agent_state()
        return {"rows": rows, "users": users, "received_today": today_n, "now": time.time(), "scanned": scanned,
                "filters": {"user": user, "source": source, "unusual": unusual},
                "live": {"running": st["running"],
                         "every_seconds": st.get("live_every_seconds"), "last": (st.get("last_live") or {}).get("finished"),
                         "next": st.get("next_live"), "busy": bool(st["running"] and st.get("live_running"))},
                "thresholds": self.thr}

    MAX_SCAN = 50000

    def _p_index(self) -> dict:
        """(module, event_id) -> row position in the final scores, rebuilt when the scores are reloaded."""
        if getattr(self, "_pidx_of", None) is not self.p:
            self._pidx = {(m, str(e)): i for i, (m, e) in enumerate(zip(self.p["module"], self.p["event_id"]))}
            self._pidx_of = self.p
        return self._pidx

    def _verdict_of(self, eid: str, mod: str, final_by_raw: dict) -> str | None:
        """The verdict of one raw event (live score if any, else final), without building its row."""
        i = self.live_by_raw.get(eid) if len(self.live) else None
        if i is not None:
            return self.live["verdict"].iat[i]
        m = {"logon": "authentication"}.get(mod, mod)
        key = (m, eid) if (m, eid) in self.final_ids else final_by_raw.get(eid)
        j = self._p_index().get(key) if key else None
        return self.p["verdict"].iat[j] if j is not None else None

    def _live_row(self, r, tz, final_by_raw) -> dict:
        eid, mod, host, u, ts, act, payload, rec = r
        try:
            pl = json.loads(payload)
        except Exception:
            pl = {}
        local = pd.Timestamp(ts).tz_convert(tz).strftime("%Y-%m-%d %H:%M:%S") if ts else ""
        score = None
        i = self.live_by_raw.get(eid) if len(self.live) else None
        if i is not None:
            score = {**self.event_row(next(self.live.iloc[[i]].itertuples())), "status": "live"}
        else:
            m = {"logon": "authentication"}.get(mod, mod)
            key = (m, eid) if (m, eid) in self.final_ids else final_by_raw.get(eid)
            if key and key in self.final_ids:
                j = self._p_index().get(key)
                if j is not None:
                    score = {**self.event_row(next(self.p.iloc[[j]].itertuples())), "status": "final"}
        return {"raw_id": eid, "user": str(u).upper(), "host": host, "source": SRC.get({"logon": "authentication"}.get(mod, mod), mod),
                "time": local, "received": time.strftime("%H:%M:%S", time.localtime(rec)), "received_ts": rec,
                "what": _raw_line(mod, act, pl), "score": score}

    def system(self) -> dict:
        """Is everything working? Data Agent (raw events, heartbeats) and the Behavior Agent's last run."""
        out = {"raw_db": str(self.raw_db.relative_to(ROOT)), "users": [], "hosts": [], "files": []}
        if self.raw_db.exists():
            con = sqlite3.connect(f"file:{self.raw_db}?mode=ro", uri=True, timeout=5)
            try:
                for u, n, a, b in con.execute("SELECT user, COUNT(*), MIN(ts_utc), MAX(ts_utc) FROM raw_events GROUP BY user"):
                    out["users"].append({"user": u, "events": n, "first": a[:19], "last": b[:19]})
                for h, t, sp, dr in con.execute("SELECT host, MAX(received_at), spool_size, dropped FROM heartbeats GROUP BY host"):
                    out["hosts"].append({"host": h, "last_seen": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)),
                                         "age_min": round((time.time() - t) / 60, 1), "spool": sp, "dropped": dr})
            finally:
                con.close()
        for p in self._files() + [self.csv_dir / "scores_path_adapter_v1.db"]:
            out["files"].append({"file": str(p.relative_to(ROOT)), "updated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(_mtime(p))) if _mtime(p) else "missing"})
        return out
