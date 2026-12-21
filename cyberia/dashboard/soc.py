"""SOC view of the dashboard (static/index.html): overview, employee case page, score comparison, decisions.

Read-only. Every number comes from the pipeline (personal_scores.csv), the risk engine and the Behavior Agent score
(risk.db: scored_events, ba_daily, ba_periods, incidents) and the Decision Agent (decision.db). Nothing here scores,
flags or decides. Ground truth of simulated employees is only sent when the page asks for it (truth=1)."""
from __future__ import annotations

import json
import re
import sqlite3

import numpy as np
import pandas as pd

from cyberia.dashboard.data import SRC, Data

SOURCES = ("authentication", "email", "device", "file", "http")          # the 5 sources, fixed order = fixed colour
_COUNT = re.compile(r"([a-z][a-z /]+?): (\d+(?:\.\d+)?) today \((?:(\d+(?:\.\d+)?)x the 30-day average|no previous days to compare)\)")


def _ro(p) -> sqlite3.Connection | None:
    if not p.exists():
        return None
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def _has(con, table: str) -> bool:
    return con is not None and con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def observed_expected(module: str, what: str, top: str, explain: list | None, meaning: str, habits: dict | None, ts: str) -> dict:
    """The responsible feature of one red event, observed vs expected, in the analyst's words when the facts allow it,
    always with the model's own measure (repair error on that input vs the employee's usual error for it)."""
    out = {"feature": top, "meaning": meaning or top, "observed": None, "expected": None, "model_ratio": None}
    row = next((e for e in explain or [] if e[0] == top), None)
    if row and row[2]:
        out["model_ratio"] = round(float(row[1]) / float(row[2]), 1)
        out["model"] = {"error": round(float(row[1]), 4), "usual_error": round(float(row[2]), 4)}
    w = str(what or "")
    if module == "volume":
        for name, n, k in _COUNT.findall(w):
            if name.replace(" ", "_") in top.replace("_day_log1p", "").replace("_vs30d", "") or top.startswith(name.replace(" ", "_")):
                out["observed"] = f"{name}: {n} today"
                out["expected"] = (f"about {float(n) / float(k):.1f} per day (30-day average)" if k
                                   else "none on the previous 30 days")
                break
    elif module == "authentication" and habits and habits.get("usual_start_of_activity") and top in ("heure", "is_unusual_time",
                                                                                                    "t_since_day_first_log1p_scaled"):
        out["observed"] = f"activity at {ts[11:16]}"
        out["expected"] = f"usually {habits['usual_start_of_activity']}–{habits['usual_end_of_activity']}"
    elif module == "authentication" and habits and habits.get("computers_used") and top in ("pc_changed_from_prev_event", "first_time_pc"):
        out["observed"] = w
        out["expected"] = "usual computers: " + ", ".join(c["pc"] for c in habits["computers_used"])
    if out["observed"] is None:
        # a daily summary whose line does not name this feature: do not repeat the whole line
        out["observed"] = "this feature's value on the day summarised above" if module == "volume" else w
        out["expected"] = (f"this employee's usual pattern: the model's error on this input is {out['model_ratio']:g}× its usual size"
                           if out["model_ratio"] else "no usual value recorded for this employee")
    return out


class Soc:
    def __init__(self, data: Data):
        self.d = data

    # ------------------------------------------------------------------ connections
    def _risk(self):
        from cyberia.risk import store
        return _ro(store.path(self.d.dataset))

    def _dec(self):
        from decision_agent import store
        return _ro(store.path(self.d.dataset))

    def _cases(self) -> list[dict]:
        con = self._dec()
        if con is None or not _has(con, "cases"):
            return []
        try:
            out = []
            for c in con.execute("SELECT c.*, d.body FROM cases c JOIN decisions d ON d.case_id=c.case_id AND d.revision=c.revision "
                                 "ORDER BY c.updated_wall DESC"):
                b = json.loads(c["body"])
                out.append({"case_id": c["case_id"], "user": c["user"], "period_id": c["period_id"], "revision": c["revision"],
                            "status": c["status"], "updated": c["updated_wall"], "hypothesis": b["hypothesis"],
                            "probability": b["risk"]["probability"], "risk": b["risk"]["risk"], "impact": b["risk"]["impact"],
                            "urgency": b["risk"]["urgency"], "action": b["action"]["chosen"], "action_status": b["action"]["status"],
                            "capacity_limited": b["action"]["capacity_limited"], "preferred": b["action"]["preferred_with_free_capacity"],
                            "incident": b["incident"], "scores": b["scores"], "config_status": b["config_status"]})
            return out
        finally:
            con.close()

    def _daily(self, con, user: str | None = None) -> pd.DataFrame:
        if not _has(con, "ba_daily"):
            return pd.DataFrame()
        q = "SELECT * FROM ba_daily" + (" WHERE user=?" if user else "") + " ORDER BY day"
        return pd.read_sql(q, con, params=(user,) if user else None)

    def _periods(self, con, user: str | None = None) -> list[dict]:
        if not _has(con, "ba_periods"):
            return []
        q = "SELECT body FROM ba_periods" + (" WHERE user=?" if user else "") + " ORDER BY start"
        return [json.loads(r[0]) for r in con.execute(q, (user,) if user else ())]

    # ------------------------------------------------------------------ overview
    def overview(self) -> dict:
        self.d.refresh()
        con = self._risk()
        if con is None:
            raise FileNotFoundError("risk.db")
        try:
            daily = self._daily(con)
            pers = self._periods(con)
            last = daily.sort_values("day").groupby("user").tail(1).set_index("user") if len(daily) else pd.DataFrame()
            peak30 = {}
            if len(daily):
                d30 = (pd.Timestamp(daily["day"].max()) - pd.Timedelta(days=29)).strftime("%Y-%m-%d")
                rec = daily[daily["day"] >= d30]
                peak30 = {"ba": rec.groupby("user")["ba_score"].max().to_dict(), "model": rec.groupby("user")["model_score"].max().to_dict()}
            risk = self.d.risk_states()["users"] if _has(con, "incidents") else {}
        finally:
            con.close()
        cases = self._cases()
        case_by_user = {}
        for c in sorted(cases, key=lambda c: -(c["risk"] or -1)):
            case_by_user.setdefault(c["user"], c)
        emps = []
        for r in self.d.rank["employees"]:
            u = r["user"]
            l = last.loc[u] if len(last) and u in last.index else None
            op = next((p for p in pers if p["user"] == u and p["open"]), None)
            c = case_by_user.get(u)
            emps.append({"user": u, "origin": r.get("origin"),
                         "decision_risk": c["risk"] if c else None, "probability": c["probability"] if c else None,
                         "action": c["action"] if c else None, "action_status": c["action_status"] if c else None,
                         "hypothesis": c["hypothesis"]["label"] if c else None, "case_id": c["case_id"] if c else None,
                         "ba_now": None if l is None or pd.isna(l["ba_score"]) else float(l["ba_score"]),
                         "ba_peak_30d": _f(peak30.get("ba", {}).get(u)), "model_peak_30d": _f(peak30.get("model", {}).get(u)),
                         "risk_engine": (risk.get(u) or {}).get("score"), "open_incidents": (risk.get(u) or {}).get("open_incidents", 0),
                         "open_period": ({"period_id": op["period_id"], "start": op["start"], "days": op["days"],
                                          "stages": [s["stage"] for s in op["stages"]]} if op else None),
                         "last_day": None if l is None else str(l["day"]), "data_problem": self.d._data_problem(u)})
        # rank: the Decision Agent's risk when there is a case, then the Behavior Agent score, then the model's
        emps.sort(key=lambda e: (-(e["decision_risk"] if e["decision_risk"] is not None else -1),
                                 -(e["ba_peak_30d"] or 0), -(e["model_peak_30d"] or 0), e["user"]))
        p = self.d.p
        real = p[p["module"] != "volume"]
        through = self.d.rank["through_day"]
        d0 = (pd.Timestamp(through) - pd.Timedelta(days=89)).strftime("%Y-%m-%d")
        al = real[(real["verdict"] == "alert") & (real["day"] >= d0)]
        per_day = al.groupby(["day", "module"]).size().unstack(fill_value=0)
        days = pd.date_range(d0, through).strftime("%Y-%m-%d")
        per_day = per_day.reindex(days, fill_value=0)
        bflags = daily[daily["ba_flag"] == 1].groupby("day").size().reindex(days, fill_value=0) if len(daily) else pd.Series(0, index=days)
        mflags = daily[daily["model_flag"] == 1].groupby("day").size().reindex(days, fill_value=0) if len(daily) else pd.Series(0, index=days)
        return {"through": through, "dataset": self.d.dataset, "employees": emps,
                "alerts_per_day": {"days": list(days), "by_source": {m: [int(x) for x in per_day[m]] if m in per_day else [0] * len(days)
                                                                       for m in SOURCES},
                                   "behavior_flags": [int(x) for x in bflags], "model_flags": [int(x) for x in mflags]},
                "open_periods": [{k: p_[k] for k in ("period_id", "user", "start", "end", "days", "ba_score_now", "ba_score_peak",
                                                    "model_score_peak", "stages_in_order", "sources")} | {"stages": [s["stage"] for s in p_["stages"]]}
                                 for p_ in pers if p_["open"]],
                "periods_total": len(pers),
                "cases": {"total": len(cases), "pending_approval": sum(c["action_status"] == "pending_approval" for c in cases),
                          "by_action": pd.Series([c["action"] for c in cases]).value_counts().to_dict() if cases else {},
                          "config_status": cases[0]["config_status"] if cases else None},
                "sources": {m: SRC[m] for m in SOURCES}, "agent": self.d.agent_state()}

    # ------------------------------------------------------------------ employee
    def user(self, u: str, truth: bool = False) -> dict:
        self.d.refresh()
        u = u.upper()
        p = self.d.p[self.d.p["user"] == u]
        if p.empty:
            raise KeyError(u)
        con = self._risk()
        try:
            daily = self._daily(con, u) if con else pd.DataFrame()
            pers = self._periods(con, u) if con else []
            incs = [dict(r) for r in con.execute("SELECT id, status, trigger, opened_at, last_evidence_at, n_evidence FROM incidents "
                                                  "WHERE user=? ORDER BY opened_at", (u,))] if _has(con, "incidents") else []
        finally:
            if con:
                con.close()
        habits = self.d.evo["habits"].get(u) or {}
        ev = p[p["module"] != "volume"]
        events = [{"t": r.timestamp, "m": r.module, "v": r.verdict, "id": str(r.event_id),
                   "w": (self.d.details.get((r.module, str(r.event_id))) or "")[:140]} for r in ev.itertuples()]
        red = p[p["verdict"].isin(["alert", "provisional"])]
        by_id = {(r.module, str(r.event_id)): r for r in red.itertuples()}
        for per in pers:
            for e in per["evidence"]:
                r = by_id.get((e["module"], e["event_id"]))
                exp = json.loads(r.explain) if r is not None and isinstance(r.explain, str) and r.explain.startswith("[") else None
                e["source_name"] = SRC.get(e["module"], e["module"])
                e["oe"] = observed_expected(e["module"], e["what"], e["top_feature"] or "", exp, self.d.meaning(e["top_feature"] or ""), habits, e["at"])
                e["rarity_1_in"] = int(round(1 / max(1 - float(r.event_risk), 1e-9))) if r is not None else None
        cases = [c for c in self._cases() if c["user"] == u]
        out = {"user": u, "origin": next((r.get("origin") for r in self.d.rank["employees"] if r["user"] == u), None),
               "first": ev["timestamp"].min() if len(ev) else None, "last": ev["timestamp"].max() if len(ev) else None,
               "events": events, "sources": {m: SRC[m] for m in SOURCES},
               "daily": json.loads(daily.drop(columns=["computed_wall"], errors="ignore").to_json(orient="records")) if len(daily) else [],
               "periods": pers, "incidents": incs, "cases": cases, "habits": habits, "data_problem": self.d._data_problem(u),
               "card": {"clean_days": (self.d.cards.get(u) or {}).get("clean_days_used", 0)}}
        if truth:
            out["truth_days"] = self.d.truth["days"].get(u, {})
        return out

    # ------------------------------------------------------------------ comparison
    def compare(self) -> dict:
        self.d.refresh()
        con = self._risk()
        if con is None:
            raise FileNotFoundError("risk.db")
        try:
            d = self._daily(con)
        finally:
            con.close()
        if not len(d):
            return {"days": 0, "agreement": {}, "users": [], "points": []}
        d = d[d["ba_score"].notna()].copy()
        m, b = d["model_flag"] == 1, d["ba_flag"] == 1
        agree = {"both": int((m & b).sum()), "model_only": int((m & ~b).sum()), "behavior_only": int((~m & b).sum()),
                 "neither": int((~m & ~b).sum())}
        users = []
        for u, g in d.groupby("user"):
            gm, gb = g["model_flag"] == 1, g["ba_flag"] == 1
            users.append({"user": u, "days": int(len(g)), "both": int((gm & gb).sum()), "model_only": int((gm & ~gb).sum()),
                          "behavior_only": int((~gm & gb).sum()), "ba_peak": float(g["ba_score"].max()), "model_peak": float(g["model_score"].max()),
                          "model_days": g.loc[gm, "day"].tolist(), "behavior_days": g.loc[gb, "day"].tolist()})
        users.sort(key=lambda x: -(x["both"] + x["model_only"] + x["behavior_only"]))
        pts = d[(d["ba_score"] > 0) | (d["model_score"] > 0)]
        return {"days": int(len(d)), "agreement": agree, "users": users,
                "points": [{"u": r.user, "d": r.day, "b": r.ba_score, "m": r.model_score, "bf": int(r.ba_flag), "mf": int(r.model_flag)}
                           for r in pts.itertuples()]}

    # ------------------------------------------------------------------ decisions
    def cases(self) -> dict:
        from decision_agent import config
        cfg = config.load()
        return {"cases": self._cases(), "config_status": cfg["status"], "to_fill": cfg["to_fill"],
                "capacity": cfg["values"]["soc_capacity"]["analyst_minutes_per_day"]}

    def case(self, cid: str) -> dict:
        con = self._dec()
        if con is None:
            raise KeyError(cid)
        try:
            revs = [json.loads(r["body"]) for r in con.execute("SELECT body FROM decisions WHERE case_id=? ORDER BY revision", (cid,))]
            if not revs:
                raise KeyError(cid)
            audit = [dict(r) for r in con.execute("SELECT id, wall, revision, step, hash, prev_hash FROM audit_log WHERE case_id=? ORDER BY id", (cid,))]
            from decision_agent.store import verify_audit
            ok = verify_audit(con)
        finally:
            con.close()
        return {"latest": revs[-1], "revisions": [{"revision": r["revision"], "decided_at": r["decided_at"], "action": r["action"]["chosen"],
                                                   "status": r["action"]["status"], "risk": r["risk"]["risk"], "hypothesis": r["hypothesis"]["label"]}
                                                  for r in revs], "audit": audit, "audit_chain": ok}


def _f(v):
    try:
        v = float(v)
        return None if v != v else v
    except (TypeError, ValueError):
        return None
