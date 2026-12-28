"""SOC view of the dashboard (static/): the case list, one employee's case, data collection, and the Lab (overview,
employee scores, score comparison; shown with --demo).

A CASE is everything open about one employee: their open incidents (risk engine, conditions A/B/C, and D = the Behavior
Agent's suspicious period) plus their open suspicious period. The analyst sees ONE number (the risk engine's score now)
and ONE label: 'sustained' when the Behavior Agent confirms a lasting pattern (open period), 'short' otherwise.

Read-only (closing a case goes through the risk engine, app.py). Every number comes from the pipeline (personal_scores.csv), the risk engine and the Behavior Agent score
(risk.db: scored_events, ba_daily, ba_periods, incidents). Nothing here scores,
flags or decides. Ground truth of simulated employees is only sent when the page asks for it (truth=1)."""
from __future__ import annotations

import json
import re
import sqlite3

import numpy as np
import pandas as pd

from behavior_agent import cards as cards_mod
from behavior_agent.risk.incidents import VERDICTS
from behavior_agent.dashboard.data import SRC, Data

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
        from behavior_agent.risk import store
        return _ro(store.path(self.d.dataset))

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
        emps = []
        for r in self.d.rank["employees"]:
            u = r["user"]
            l = last.loc[u] if len(last) and u in last.index else None
            op = next((p for p in pers if p["user"] == u and p["open"]), None)
            emps.append({"user": u, "origin": r.get("origin"),
                         "ba_now": None if l is None or pd.isna(l["ba_score"]) else float(l["ba_score"]),
                         "ba_peak_30d": _f(peak30.get("ba", {}).get(u)), "model_peak_30d": _f(peak30.get("model", {}).get(u)),
                         "risk_engine": (risk.get(u) or {}).get("score"), "open_incidents": (risk.get(u) or {}).get("open_incidents", 0),
                         "open_period": ({"period_id": op["period_id"], "start": op["start"], "days": op["days"],
                                          "stages": [s["stage"] for s in op["stages"]]} if op else None),
                         "last_day": None if l is None else str(l["day"]), "data_problem": self.d._data_problem(u)})
        # rank: the Behavior Agent score, then the model's
        emps.sort(key=lambda e: (-(e["ba_peak_30d"] or 0), -(e["model_peak_30d"] or 0), e["user"]))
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
        out = {"user": u, "origin": next((r.get("origin") for r in self.d.rank["employees"] if r["user"] == u), None),
               "first": ev["timestamp"].min() if len(ev) else None, "last": ev["timestamp"].max() if len(ev) else None,
               "events": events, "sources": {m: SRC[m] for m in SOURCES},
               "daily": json.loads(daily.drop(columns=["computed_wall"], errors="ignore").to_json(orient="records")) if len(daily) else [],
               "periods": pers, "incidents": incs, "habits": habits, "data_problem": self.d._data_problem(u),
               "card": {"clean_days": (self.d.cards.get(u) or {}).get("clean_days_used", 0)}}
        if truth:
            out["truth_days"] = self.d.truth["days"].get(u, {})
        return out

    # ------------------------------------------------------------------ cases (the analyst's view)
    def _case_rows(self, con) -> tuple[dict, dict, dict]:
        """Open incidents (with their first evidence) and the latest AI finding of each employee."""
        incs, finding = {}, {}
        if not _has(con, "incidents"):
            return incs, finding, {}
        for r in con.execute("SELECT i.*, (SELECT module || '|' || COALESCE(top_feature, '') FROM incident_evidence e WHERE e.incident_id=i.id "
                             "ORDER BY contribution DESC LIMIT 1) AS strongest FROM incidents i WHERE status='open' ORDER BY opened_at"):
            r = dict(r)
            mod, _, feat = (r.pop("strongest") or "|").partition("|")
            r["first_what"] = (f"{SRC.get(mod, mod)}, {featName(self.d.meaning(feat))}" if feat else SRC.get(mod, mod)) if mod else ""
            incs.setdefault(r["user"], []).append(r)
        for r in con.execute("SELECT i.user, f.body, f.written, f.status FROM findings f JOIN incidents i ON i.id=f.incident_id "
                             "WHERE i.status='open' ORDER BY f.written"):
            if r["status"] == "explained":
                finding[r["user"]] = {**json.loads(r["body"]), "written": r["written"]}
        closed = {}
        for r in con.execute("SELECT user, COUNT(*) FROM incidents WHERE status='resolved' GROUP BY user"):
            closed[r[0]] = r[1]
        return incs, finding, closed

    def _case(self, u: str, op: dict | None, incs: list[dict], risk: dict, finding: dict | None) -> dict:
        since = min([x for x in [op["start"] if op else None] + [i["opened_at"][:10] for i in incs] if x], default=None)
        srcs = sorted(({m for i in incs for m in json.loads(i.get("modules") or "[]")} | set(op["sources"] if op else [])) & set(SOURCES),
                      key=SOURCES.index)                       # the 5 sources (the daily summary is not one)
        return {"user": u, "label": "sustained" if op else "short", "label_text": LABELS["sustained" if op else "short"],
                "risk": risk.get("score"), "why": _why(op, incs), "since": since, "sources": srcs,
                "stages": [s["stage"] for s in op["stages"]] if op else [], "period": ({k: op[k] for k in ("period_id", "start", "days")} if op else None),
                "incidents": [{"id": i["id"], "trigger": i["trigger"], "opened_at": i["opened_at"]} for i in incs],
                "ai": (finding or {}).get("most_likely"), "ai_written": (finding or {}).get("written")}

    def _last_decision(self, u: str) -> dict | None:
        con = self._risk()
        try:
            r = con.execute("SELECT verdict, resolved_at FROM incidents WHERE user=? AND status='resolved' ORDER BY resolved_at DESC LIMIT 1",
                            (u,)).fetchone() if _has(con, "incidents") else None
        finally:
            con.close()
        return dict(r) if r else None

    def _status_of(self, u: str, op: dict | None = None) -> dict:
        """An employee without a case: watching (case closed, its sustained pattern still open: a new case opens only if
        the pattern changes), learning (no personal card yet), no data, or normal."""
        if op:
            last = self._last_decision(u) or {}
            v = VERDICTS.get(last.get("verdict"), "no verdict")
            return {"status": "watching", "problem": self.d._data_problem(u),
                    "text": f"case closed {str(last.get('resolved_at') or '')[:10]} ({v}); its sustained pattern ({op['days']} days) is still "
                            f"open: a new case opens if it changes"}
        st = self.d.evo["status"].get(u) or {}
        card = self.d.cards.get(u) or {}
        problem = self.d._data_problem(u)
        if not cards_mod.has_card(card.get("clean_days_used", 0)):
            return {"status": "learning", "text": f"learning: no personal card yet ({card.get('days_scored', 0)} days seen; clean days count "
                                                  f"after {cards_mod.QUARANTINE_DAYS} days)", "problem": problem}
        if st.get("no_activity_longer_than_ever") or st.get("silent"):
            return {"status": "no_data", "text": problem or "no recent data", "problem": problem}
        return {"status": "normal", "text": "normal", "problem": problem}

    def cases(self) -> dict:
        """Only SUSPICIOUS employees (decision_agent.facts.suspicion: risk above 80 in the last 14 days, after their last
        closed case). Everyone else is on the Data page."""
        from decision_agent.facts import PEAK_DAYS, SUSPICIOUS_AT, suspicion
        from behavior_agent.risk import policy as rpolicy
        self.d.refresh()
        con = self._risk()
        if con is None:
            raise FileNotFoundError("risk.db")
        try:
            pers = [p for p in self._periods(con) if p["open"]]
            incs, finding, _ = self._case_rows(con)
            risk = self.d.risk_states()["users"]
            pol = rpolicy.load(self.d.dataset)
            susp = {u: suspicion(con, u, pol) for u in risk}
        finally:
            con.close()
        sus = sorted(u for u, x in susp.items() if x["suspicious"])
        recs, watch = self._recommendations(sus)
        out = []
        for u in sus:
            op = next((p for p in pers if p["user"] == u), None)
            c = self._case(u, op, incs.get(u, []), risk.get(u) or {}, finding.get(u))
            if not c["why"]:
                c["why"] = f"risk above {SUSPICIOUS_AT}: unusual activity building up (an incident opens at 90)"
            out.append({**c, "rec": recs.get(u), "watchlist": u in watch, "peak": susp[u]["peak"], "peak_at": susp[u]["peak_at"]})
        # the AI's priority first, when its recommendation still matches the case and was not rejected; then the risk
        prio = lambda c: int(c["rec"]["priority"][1]) if c["rec"] and c["rec"]["up_to_date"] and c["rec"]["status"] in ("pending", "approved", "info") \
            and c["rec"]["priority"] else 9
        out.sort(key=lambda c: (prio(c), -(c["peak"] or 0), c["user"]))
        hosts = self.d.system()["hosts"]
        stale = [h for h in hosts if h["age_min"] > 15]
        agent = self.d.agent_state()
        problems = sum(1 for u in {r["user"] for r in self.d.rank["employees"]} if self.d._data_problem(u))
        return {"through": self.d.rank["through_day"], "cases": out, "threshold": SUSPICIOUS_AT, "peak_days": PEAK_DAYS, "employees": len(risk),
                "counts": {"suspicious": len(out),
                           "awaiting_approval": sum(bool(c["rec"] and c["rec"]["status"] == "pending" and c["rec"]["up_to_date"]) for c in out),
                           "not_analysed": sum(not (c["rec"] and c["rec"]["up_to_date"] and c["rec"]["status"] not in ("withdrawn", "failed")) for c in out),
                           "data_problems": problems},
                "alerts": ([f"Data Agent silent on {', '.join(h['host'] for h in stale)} (last heartbeat {_ago(min(h['age_min'] for h in stale))})"]
                           if stale else []) +
                          ([] if agent.get("running") else ["The Behavior Agent is not running: no live scoring (start: uv run python -m behavior_agent.service)"]),
                "verdicts": VERDICTS}

    def case(self, u: str, demo: bool = False) -> dict:
        """Everything about one employee's case: the AI finding, stages, timeline (risk per day + events), evidence,
        habits and data status, earlier closed cases."""
        u = u.upper()
        U = self.user(u, truth=demo)
        con = self._risk()
        try:
            incs, finding, _ = self._case_rows(con)
            incs = incs.get(u, [])
            pers = [p for p in self._periods(con, u) if p["open"]]
            risk_daily = [{"day": d, "score": sc} for d, sc in con.execute(
                "SELECT substr(at,1,10), MAX(score_after) FROM risk_log WHERE user=? AND score_after IS NOT NULL GROUP BY 1 ORDER BY 1", (u,))]
            closed = [dict(r) for r in con.execute("SELECT id, opened_at, resolved_at, verdict, analyst, resolution, trigger FROM incidents "
                                                    "WHERE user=? AND status='resolved' ORDER BY resolved_at DESC", (u,))]
        finally:
            con.close()
        risk = (self.d.risk_states()["users"].get(u) or {})
        op = pers[0] if pers else None
        detail = [self.d.incident(i["id"]) for i in incs]
        # the AI finding of the case: the newest explained finding of its open incidents
        fs = sorted([{**f, "incident": x["id"]} for x in detail for f in x["findings"] if f.get("status") == "explained"],
                    key=lambda f: f.get("written") or "", reverse=True)
        # evidence: the incidents' red events, with the period's observed-vs-expected where the period has the event
        oe = {(e["module"], e["event_id"]): e for p in U["periods"] for e in p["evidence"]}
        ev, seen = [], set()
        for x in detail:
            for e in x["evidence"]:
                k = (e["module"], e["event_id"])
                if k in seen:
                    continue
                seen.add(k)
                pe = oe.get(k) or {}
                ev.append({"at": e["at"], "module": e["module"], "event_id": e["event_id"], "what": e["what"],
                           "unusual": e.get("meaning") or e.get("top_feature") or "", "rarity_1_in": e.get("rarity_1_in"),
                           "observed": (pe.get("oe") or {}).get("observed"), "expected": (pe.get("oe") or {}).get("expected"),
                           "stage": pe.get("stage"), **({"truth": e.get("truth")} if demo else {})})
        for k, pe in oe.items():                      # period evidence not (yet) in an incident
            if k not in seen and op and op["start"] <= pe["at"][:10] <= op["end"]:
                seen.add(k)
                ev.append({"at": pe["at"], "module": pe["module"], "event_id": pe["event_id"], "what": pe["what"],
                           "unusual": (pe.get("oe") or {}).get("meaning") or pe.get("top_feature") or "", "rarity_1_in": pe.get("rarity_1_in"),
                           "observed": (pe.get("oe") or {}).get("observed"), "expected": (pe.get("oe") or {}).get("expected"), "stage": pe.get("stage")})
        ev.sort(key=lambda e: e["at"])
        from decision_agent.facts import SUSPICIOUS_AT, suspicion
        from behavior_agent.risk import policy as rpolicy, store as rstore
        c2 = rstore.connect(rstore.path(self.d.dataset), readonly=True)
        try:
            susp = suspicion(c2, u, rpolicy.load(self.d.dataset))
        finally:
            c2.close()
        suspicious = susp["suspicious"]
        head = self._case(u, op, incs, risk, fs[0] if fs else None) if (incs or suspicious) else None
        if head:
            head["suspicious"], head["threshold"], head["peak"], head["peak_at"] = suspicious, SUSPICIOUS_AT, susp["peak"], susp["peak_at"]
            head["why"] = head["why"] or f"risk above {SUSPICIOUS_AT}: unusual activity building up (an incident opens at 90)"
        if head:
            recs, watch = self._recommendations([u], full=True)
            head["recommendation"], head["watchlist"] = recs.get(u), u in watch
        return {"user": u, "origin": U["origin"], "case": head, "status": None if head else self._status_of(u, op),
                "finding": fs[0] if fs else None, "investigating": any(x.get("needs_finding") for x in detail),
                "period": op, "evidence": ev[-300:], "evidence_total": len(ev),
                "timeline": {"events": U["events"], "periods": U["periods"], "risk_daily": risk_daily, "first": U["first"], "last": U["last"],
                             **({"truth_days": U.get("truth_days", {})} if demo else {})},
                "habits": U["habits"], "data_problem": U["data_problem"], "data_status": self.d.evo["status"].get(u) or {},
                "card": U["card"], "closed_cases": closed, "verdicts": VERDICTS}

    def _recommendations(self, users: list[str], full: bool = False) -> tuple[dict, set]:
        """The Decision Agent's latest recommendation of each case (read-only) and the Response Agent's watchlist."""
        from behavior_agent.risk import policy as rpolicy, store as rstore
        from decision_agent import agent as dagent, store as dstore
        from response_agent.agent import watchlist
        con = rstore.connect(rstore.path(self.d.dataset), readonly=True)
        try:
            pol, out = rpolicy.load(self.d.dataset), {}
            for u in users:
                r = dagent.current(con, u, pol, self.d.dataset)
                if r is None:
                    continue
                if full:
                    r["history"] = dstore.history(con, u)
                else:
                    r = {k: r.get(k) for k in ("rec_id", "status", "priority", "meaning", "confidence", "up_to_date", "written", "origin")}
                out[u] = r
            return out, set(watchlist(con))
        finally:
            con.close()

    def collection(self) -> dict:
        """Is the data arriving? Per employee and source (collected / silent / not collected), machines' heartbeats,
        and the Behavior Agent's live scoring."""
        from decision_agent.facts import suspicion
        from behavior_agent.risk import policy as rpolicy, store as rstore
        self.d.refresh()
        sysinfo = self.d.system()
        st = self.d.evo["status"]
        rows = []
        con = rstore.connect(rstore.path(self.d.dataset), readonly=True) if rstore.path(self.d.dataset).exists() else None
        pol = rpolicy.load(self.d.dataset)
        for u in sorted({r["user"] for r in self.d.rank["employees"]}):
            s = st.get(u) or {}
            sus = suspicion(con, u, pol) if con else {}
            rows.append({"user": u, "sources": {k: (v or {}).get("status", "not collected") for k, v in (s.get("sources") or {}).items()},
                         "last_activity": s.get("last_activity_day"), "problem": self.d._data_problem(u), **self._status_of(u),
                         "risk_now": sus.get("now"), "risk_peak": sus.get("peak"), "risk_status": sus.get("status")})
        if con:
            con.close()
        return {"through": self.d.rank["through_day"], "employees": rows, "hosts": sysinfo["hosts"], "agent": self.d.agent_state()}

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


TRIGGER_WHY = {"A": "one very rare event", "B": "unusual events built up over several days",
               "C": "linked unusual events from several sources", "D": "sustained behaviour over several weeks"}
LABELS = {"sustained": "Sustained pattern", "short": "Short burst"}


def _why(op: dict | None, incs: list[dict]) -> str:
    """One sentence: why this case is in the list (facts already stored, no new scoring)."""
    if op:
        n = len(op.get("stages", []))
        return f"{op['days']} days above their usual level · {n} of 4 attack stages"
    if not incs:
        return ""
    i = incs[-1]
    srcs = [SRC.get(m, m) for m in json.loads(i.get("modules") or "[]")]
    if i["trigger"] == "A" and i.get("first_what"):
        txt = f"one very rare event ({i['first_what'][:80]})"
    elif i["trigger"] == "C" and srcs:
        srcs = [x for x in srcs if x != SRC.get("volume")] or srcs
        txt = f"linked unusual events: {', '.join(srcs)}"
    else:
        txt = TRIGGER_WHY.get(i["trigger"], i.get("reason") or "")
    return txt + (f" (+{len(incs) - 1} more incident{'s' if len(incs) > 2 else ''})" if len(incs) > 1 else "")


def featName(t: str) -> str:
    return re.sub(r" ?compared with the user's average of the previous 30 days", " (vs own 30-day average)", str(t or ""), flags=re.I)


def _ago(minutes: float) -> str:
    m = int(minutes)
    return f"{m} min ago" if m < 120 else f"{m // 60} h ago" if m < 2880 else f"{m // 1440} days ago"


def _f(v):
    try:
        v = float(v)
        return None if v != v else v
    except (TypeError, ValueError):
        return None
