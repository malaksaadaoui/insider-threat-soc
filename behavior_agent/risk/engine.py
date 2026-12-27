"""RealTimeRiskEngine: called after every live scoring pass (process) and at the night close (replay).

For every new or changed scored event, in time order, employee by employee (never mixed):
  1. dedupe: (module, event_id) is the key; an event already seen with the same scores is skipped; a changed score
     (web hours grow during their hour; final scores replace live ones) replaces the old one, it is not added twice
  2. evidence = red events: contribution from rarity (calibrate.py) x reliability; link keys (links.py)
  3. risk of the employee at the event's time (trigger.assess: repeats damped, two clocks, linked events counted once)
  4. trigger A/B/C (trigger.decide) -> open an incident or add to the open one it is linked to (incidents.py)
     (trigger D, sustained behaviour, comes from the Behavior Agent score: behavior_score.link_periods)
  5. one line in risk_log: before, contribution, after, risk score 0-100 before/after, state, incident, why
Decay never deletes anything. Resolved incidents' evidence no longer counts in the risk (the administrator looked at it).

    python -m behavior_agent.risk.engine --rebuild      # rebuild risk.db from the final + live scores already on disk
"""
from __future__ import annotations

import argparse
import json
import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from behavior_agent import artifacts
from behavior_agent.risk import calibrate, incidents, links, policy, store, trigger

ROOT = artifacts.ROOT
log = logging.getLogger("behavior_agent.risk")
LOCK = threading.RLock()          # one writer: live thread and night close share it


def epoch(ts) -> float:
    """Seconds of a LOCAL time without zone (event times are local; 'now' too): same rule for both, no time zone shift."""
    return pd.Timestamp(ts).tz_localize(None).timestamp() if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts).timestamp()


def _num(v, default=0.0):
    try:
        v = float(v)
        return default if v != v else v
    except (TypeError, ValueError):
        return default


class Engine:
    def __init__(self, dataset: str = "unified", db: Path | None = None, pol: dict | None = None, now=None):
        self.dataset = dataset
        self.pol = pol or policy.load(dataset)
        self.db = Path(db) if db else store.path(dataset)
        self.now = now                     # for tests / evaluation: a fixed "now" (datetime); default: real time

    def _now(self) -> datetime:
        return self.now or datetime.now()

    # -------------------------------------------------------------- 1. ingest (dedupe, evidence, keys)
    def ingest(self, con, rows: pd.DataFrame, status: str) -> dict:
        if rows is None or not len(rows):
            return {"rows": 0, "new": 0, "changed": 0}
        rows = rows.copy()
        rows["event_id"] = rows["event_id"].astype(str)
        rows["_t"] = [epoch(x) for x in rows["timestamp"]]
        tmin = float(rows["_t"].min())
        old = {(m, e): (v, c) for m, e, v, c in con.execute(
            "SELECT module, event_id, version, contribution FROM scored_events WHERE t >= ?", (tmin - 1,))}
        new_n = chg = 0
        up, keyrows = [], []
        for r in rows.to_dict("records"):
            k = (r["module"], r["event_id"])
            alert = int(_num(r.get("alert")))
            prov = 1 if str(r.get("provisional")).lower() in ("true", "1", "1.0") else 0
            er = _num(r.get("event_risk"))
            card = str(r.get("card_source") or "")
            version = f"{alert}|{round(_num(r.get('surprise')), 4)}|{round(er, 7)}|{card}|{prov}"
            c = calibrate.contribution(alert, er, self.pol)
            rel = calibrate.reliability(card, prov, self.pol)
            what = str(r.get("what") or r["module"])
            ks = links.keys(r["module"], what)
            if k in old and old[k][0] == version:
                con.execute("UPDATE scored_events SET status=? WHERE module=? AND event_id=? AND status<>?", (status, k[0], k[1], status))
                continue
            was = old.get(k)
            # a non-red event that is new, or that was never red, needs no risk work; anything else is re-assessed
            processed = 1 if (c == 0 and (was is None or was[1] == 0)) else 0
            new_n += was is None; chg += was is not None
            up.append((r["module"], r["event_id"], str(r["user"]).upper(), str(r["timestamp"])[:19], r["_t"], str(r["day"]), status,
                       _num(r.get("surprise")), er, alert, prov, card, str(r.get("top_feature") or ""), what, json.dumps(ks),
                       calibrate.rarity(er, self.pol), rel, c, version, processed, incidents.wall()))
            keyrows += [(str(r["user"]).upper(), kk, r["module"], r["event_id"], r["_t"]) for kk in ks]
        con.executemany("INSERT INTO scored_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(module, event_id) DO UPDATE SET "
                        "user=excluded.user, ts=excluded.ts, t=excluded.t, day=excluded.day, status=excluded.status, surprise=excluded.surprise, "
                        "event_risk=excluded.event_risk, alert=excluded.alert, provisional=excluded.provisional, card_source=excluded.card_source, "
                        "top_feature=excluded.top_feature, what=excluded.what, keys=excluded.keys, rarity=excluded.rarity, "
                        "reliability=excluded.reliability, contribution=excluded.contribution, version=excluded.version, "
                        "processed=excluded.processed, updated_wall=excluded.updated_wall", up)
        con.executemany("INSERT INTO event_keys VALUES(?,?,?,?,?) ON CONFLICT DO NOTHING", keyrows)
        return {"rows": int(len(rows)), "new": new_n, "changed": chg}

    # -------------------------------------------------------------- 2-5. assess pending events
    def evidence(self, con, user: str) -> list[dict]:
        excl = incidents.resolved_members(con, user)
        items = []
        for r in con.execute("SELECT module, event_id, t, day, contribution, reliability, keys, top_feature FROM scored_events "
                             "WHERE user=? AND contribution > 0 ORDER BY t, module, event_id", (user,)):
            if (r["module"], r["event_id"]) in excl:
                continue
            items.append({"module": r["module"], "event_id": r["event_id"], "t": r["t"], "day": r["day"], "c": r["contribution"],
                          "rel": r["reliability"], "keys": json.loads(r["keys"] or "[]"), "sig": (r["module"], r["top_feature"])})
        trigger.damping(items, self.pol)
        return items

    def run_pending(self, con) -> dict:
        todo = con.execute("SELECT * FROM scored_events WHERE processed=0 ORDER BY t, module, event_id").fetchall()
        by_user: dict = {}
        for r in todo:
            by_user.setdefault(r["user"], []).append(r)
        opened, attached = [], 0
        recent_from = epoch(self._now() - timedelta(days=self.pol["investigation"]["llm_recent_days"]))
        for user, rows in by_user.items():
            st = con.execute("SELECT * FROM risk_state WHERE user=?", (user,)).fetchone()
            prev = {"short": st["short"] if st else 0.0, "long": st["long"] if st else 0.0, "state": st["state"] if st else "NORMAL",
                    "score": (json.loads(st["detail"]) or {}).get("score", 0) if st and st["detail"] else 0}
            for r in rows:
                items = self.evidence(con, user)
                a = trigger.assess(items, r["t"], self.pol)
                key = (r["module"], r["event_id"])
                new = next((it for it in items if (it["module"], it["event_id"]) == key), None)
                mm = incidents.member_map(con, user)
                d = trigger.decide(a, new, self.pol, bool(mm))
                touched, why_txt = set(), []
                if new:                                   # linked to evidence of an open incident -> same incident
                    cl = trigger.cluster_of(a, key)
                    linked = [mm[m] for m in (cl["members"] if cl else []) if m in mm]
                    if linked and key not in mm:
                        attached += incidents.attach(con, linked[0], [r], "linked to this incident's evidence")
                        touched.add(linked[0]); why_txt.append(f"added to {linked[0]} (linked)")
                        mm[key] = linked[0]
                for cond in d["met"]:
                    mem = [m for m in cond["members"]]
                    hit = next((mm[m] for m in mem if m in mm), None)
                    if hit is None and cond["condition"] == "B":
                        opn = incidents.open_incidents(con, user)
                        hit = opn[-1]["id"] if opn else None
                    if hit is None:
                        hit = incidents.create(con, user, r["ts"], cond, a); opened.append(hit)
                        why_txt.append(f"opened {hit}: {cond['why']}")
                    rows_m = [con.execute("SELECT * FROM scored_events WHERE module=? AND event_id=?", m).fetchone() for m in mem if m not in mm]
                    attached += incidents.attach(con, hit, [x for x in rows_m if x is not None], f"condition {cond['condition']}: {cond['why']}")
                    for m in mem:
                        mm.setdefault(m, hit)
                    touched.add(hit)
                for iid in touched:
                    incidents.refresh(con, iid, a, r["t"] >= recent_from, self.pol)
                if not new and r["contribution"] == 0:
                    for (iid,) in con.execute("SELECT incident_id FROM incident_evidence WHERE module=? AND event_id=?", key).fetchall():
                        con.execute("UPDATE incident_evidence SET later_note=? WHERE incident_id=? AND module=? AND event_id=?",
                                    (f"{incidents.wall()}: its score later went below the limit (status {r['status']})", iid, *key))
                state = "INVESTIGATING" if incidents.open_incidents(con, user) else d["state"]
                kind = "new red event" if new else "score went below the limit"
                pr = trigger.pressure(a, self.pol); sc = trigger.score100(pr)
                con.execute("INSERT INTO risk_log(user, at, wall, kind, module, event_id, contribution, short_before, short_after, long_before, "
                            "long_after, state_before, state_after, incident_id, reason, score_before, score_after, pressure_after) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (user, r["ts"], incidents.wall(), kind, r["module"], r["event_id"],
                             round(new["c"] * new["rel"] * new.get("w", 1.0), 4) if new else 0.0,
                             round(prev["short"], 4), a["short"], round(prev["long"], 4), a["long"], prev["state"], state,
                             ",".join(sorted(touched)) or None,
                             "; ".join([c["why"] for c in d["met"]] + why_txt) or None, prev["score"], sc, pr))
                prev = {"short": a["short"], "long": a["long"], "state": state, "score": sc}
                con.execute("UPDATE scored_events SET processed=1 WHERE module=? AND event_id=?", key)
            con.execute("INSERT INTO risk_state VALUES(?,?,?,?,?,?,?) ON CONFLICT(user) DO UPDATE SET state=excluded.state, short=excluded.short, "
                        "long=excluded.long, at=excluded.at, wall=excluded.wall, detail=excluded.detail",
                        (user, prev["state"], prev["short"], prev["long"], rows[-1]["ts"], incidents.wall(), json.dumps({"score": prev["score"]})))
        return {"assessed": len(todo), "employees": len(by_user), "incidents_opened": opened, "evidence_attached": attached}

    def backfill_scores(self, con) -> int:
        """risk_log lines written before the 0-100 score existed: compute it again (same evidence, same time)."""
        users = [r[0] for r in con.execute("SELECT DISTINCT user FROM risk_log WHERE score_after IS NULL AND long_after IS NOT NULL")]
        n = 0
        for u in users:
            items = self.evidence(con, u)
            prev = 0
            for r in con.execute("SELECT id, at, score_after FROM risk_log WHERE user=? AND long_after IS NOT NULL ORDER BY id", (u,)).fetchall():
                if r["score_after"] is None:
                    pr = trigger.pressure(trigger.assess(items, epoch(r["at"]), self.pol), self.pol)
                    sc = trigger.score100(pr)
                    con.execute("UPDATE risk_log SET score_before=?, score_after=?, pressure_after=? WHERE id=?", (prev, sc, pr, r["id"]))
                    n += 1
                else:
                    sc = r["score_after"]
                prev = sc
        return n

    # -------------------------------------------------------------- entry points
    def process(self, rows: pd.DataFrame, status: str = "live") -> dict:
        with LOCK:
            con = store.connect(self.db)
            try:
                con.execute("BEGIN")
                self.backfill_scores(con)
                ing = self.ingest(con, rows, status)
                res = self.run_pending(con)
                store.set_meta(con, f"last_{status}", {"wall": incidents.wall(), **ing, **{k: v for k, v in res.items() if k != "incidents_opened"}})
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK"); raise
            finally:
                con.close()
        return {**ing, **res, "policy": self.pol["version"]}

    def replay(self, final_rows: pd.DataFrame, through_day: str) -> dict:
        """Night close: the final scores of the closed days replace the live ones (same key, so no double count).
        Live-only events of closed days that the final run does not have stop counting (kept, marked)."""
        with LOCK:
            con = store.connect(self.db)
            try:
                con.execute("BEGIN")
                self.backfill_scores(con)
                ing = self.ingest(con, final_rows, "final")
                final_keys = set(zip(final_rows["module"], final_rows["event_id"].astype(str))) if len(final_rows) else set()
                gone = [(r["module"], r["event_id"]) for r in con.execute(
                    "SELECT module, event_id FROM scored_events WHERE status='live' AND day <= ?", (through_day,))
                    if (r["module"], r["event_id"]) not in final_keys]
                for m, e in gone:
                    con.execute("UPDATE scored_events SET status='live, not in final', contribution=0, "
                                "processed=CASE WHEN contribution > 0 THEN 0 ELSE 1 END WHERE module=? AND event_id=?", (m, e))
                res = self.run_pending(con)
                store.set_meta(con, "last_final", {"wall": incidents.wall(), "through_day": through_day, **ing, "live_not_in_final": len(gone),
                                                   **{k: v for k, v in res.items() if k != "incidents_opened"}})
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK"); raise
            finally:
                con.close()
        return {**ing, **res, "live_not_in_final": len(gone)}

    def resolve(self, iid: str, note: str = "", verdict: str | None = None, analyst: str | None = None) -> dict:
        with LOCK:
            con = store.connect(self.db)
            try:
                con.execute("BEGIN")
                inc = incidents.resolve(con, iid, note, verdict, analyst)
                self._after_close(con, inc["user"])
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK"); raise
            finally:
                con.close()
        return inc

    def close_case(self, user: str, verdict: str, note: str = "", analyst: str | None = None) -> dict:
        """The administrator's decision on one employee's case: every open incident of the employee is closed with the
        same verdict and note. The evidence stays; it stops counting in the risk."""
        if verdict not in incidents.VERDICTS:
            raise ValueError(f"unknown verdict {verdict!r} (one of {', '.join(incidents.VERDICTS)})")
        with LOCK:
            con = store.connect(self.db)
            try:
                con.execute("BEGIN")
                ids = [r["id"] for r in incidents.open_incidents(con, user)]
                if not ids:
                    raise KeyError(f"no open case for {user}")
                closed = [incidents.resolve(con, iid, note, verdict, analyst) for iid in ids]
                self._after_close(con, user)
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK"); raise
            finally:
                con.close()
        return {"user": user, "verdict": verdict, "closed": [c["id"] for c in closed]}

    def _after_close(self, con, u: str) -> None:
        if not incidents.open_incidents(con, u):          # the state follows the risk again
            a = trigger.assess(self.evidence(con, u), epoch(self._now()), self.pol)
            st = trigger.decide(a, None, self.pol, False)["state"]
            con.execute("UPDATE risk_state SET state=?, short=?, long=?, wall=? WHERE user=?", (st, a["short"], a["long"], incidents.wall(), u))


# ------------------------------------------------------------------ read side (dashboard, investigator)
def snapshot(con, user: str, pol: dict, at: datetime | None = None) -> dict:
    """Risk of the employee NOW (decayed to `at`), with the clusters that make it. Read-only."""
    eng = Engine.__new__(Engine); eng.pol = pol
    items = eng.evidence(con, user)
    t = epoch(at or datetime.now())
    a = trigger.assess(items, t, pol)
    has_open = bool(incidents.open_incidents(con, user))
    st = "INVESTIGATING" if has_open else trigger.decide(a, None, pol, False)["state"]
    pr = trigger.pressure(a, pol)
    return {"user": user, "short": a["short"], "long": a["long"], "state": st, "pressure": pr, "score": trigger.score100(pr),
            "alert": has_open or trigger.score100(pr) >= trigger.ALERT_AT,
            "clusters": [{**{k: v for k, v in c.items() if k != "last_t"}, "members": [list(m) for m in c["members"]]} for c in a["clusters"][:10]]}


def rebuild(dataset: str = "unified") -> dict:
    """Start again from the scores on disk (final personal scores + today's live scores). Closed incidents stay closed
    only if the file is kept: this REPLACES risk.db (the old one is kept as risk.db.bak)."""
    from behavior_agent.dashboard.data import Data
    p = store.path(dataset)
    if p.exists():
        bak = p.with_suffix(".db.bak")
        if bak.exists():
            bak.unlink()
        p.replace(bak)
        for x in (p.with_name(p.name + "-wal"), p.with_name(p.name + "-shm")):
            if x.exists():
                x.unlink()
    d = Data(dataset); d.refresh()
    fin = d.p.copy()
    fin["what"] = [d.details.get((m, str(e))) or m for m, e in zip(fin["module"], fin["event_id"])]
    eng = Engine(dataset)
    out = {"final": eng.replay(fin, d.rank["through_day"])}
    if len(d.live):
        out["live"] = eng.process(d.live, "live")
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--backfill", action="store_true", help="add the 0-100 score to old risk_log lines (no other change)")
    a = ap.parse_args()
    if a.rebuild:
        print(json.dumps(rebuild(a.dataset), indent=1, default=str))
    elif a.backfill:
        eng = Engine(a.dataset)
        with LOCK:
            con = store.connect(eng.db)
            try:
                con.execute("BEGIN"); n = eng.backfill_scores(con); con.execute("COMMIT")
            finally:
                con.close()
        print(f"{n} risk_log lines got a score")


if __name__ == "__main__":
    main()
