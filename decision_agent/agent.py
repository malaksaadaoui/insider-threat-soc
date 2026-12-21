"""The Risk & Decision Agent, event-driven: every new Behavior Agent report (risk.db ba_reports) is handled once.

  1 intake      one case per employee and incident. The incident is the Behavior Agent's suspicious period
                (report.period_id); a new report on the same period updates the same case (a new revision). The risk
                engine's incidents that overlap the period are linked to the case, never merged.
  2 context     context.py (unknown is never safe)
  3 hypothesis  hypothesis.py (code, no score threshold)
  4 risk        calibration.py (probability) + risk.py (impact, urgency)
  5 action      action.py (lowest expected cost within SOC capacity; strong actions pending approval)
  7 output      the decision JSON: data/pipeline/<dataset>/decisions/outbox/<case>-r<revision>.json (for the Response
                Agent), decision.db (dashboard), and the hash-chained audit log (one line per step)
Not built yet: 6 (LLM explanation + validator: the "explanation" field is null), 8 (recalibration from analyst feedback
is stored by record_feedback() and used by calibration.py, but there is no dashboard form for it yet).

    python -m decision_agent.agent                  # handle every pending Behavior Agent report
    python -m decision_agent.agent --rebuild        # forget consumed reports and decide every report again (new revisions)"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime

from cyberia.risk import policy as rpolicy, store as rstore
from decision_agent import action, calibration, config, context, hypothesis, risk, store

log = logging.getLogger("decision_agent")
SCHEMA = "cyberia.decision/v1"


def case_id_of(report: dict) -> str:
    return "CASE-" + report["period_id"].removeprefix("PER-")


def pending_reports(dataset: str, rcon=None, dcon=None) -> list[dict]:
    """Behavior Agent reports not handled yet, oldest first (one report per new or materially changed period)."""
    rp = rstore.path(dataset)
    if rcon is None and not rp.exists():
        return []
    rc = rcon or rstore.connect(rp, readonly=True)
    try:
        # a report on a period that no longer exists (recomputed away: e.g. live scores replaced by the night's final
        # ones) is not a case
        reps = [json.loads(r["body"]) for r in rc.execute("SELECT r.body FROM ba_reports r JOIN ba_periods p ON p.period_id=r.period_id "
                                                         "ORDER BY r.written, r.rowid")]
    finally:
        if rcon is None:
            rc.close()
    dc = dcon or store.connect(store.path(dataset))
    try:
        done = {r[0] for r in dc.execute("SELECT report_id FROM consumed_reports")}
    finally:
        if dcon is None:
            dc.close()
    # only the latest report of each period matters; older unhandled ones are consumed with it
    latest = {}
    for r in reps:
        if r["report_id"] not in done:
            latest[r["period_id"]] = r
    return sorted(latest.values(), key=lambda r: r["written"])


def _past_verdicts(dcon, user: str) -> list[dict]:
    out = []
    for f in dcon.execute("SELECT f.case_id, f.verdict, f.wall, d.body FROM feedback f JOIN cases c ON c.case_id=f.case_id "
                          "LEFT JOIN decisions d ON d.case_id=c.case_id AND d.revision=c.revision WHERE c.user=? ORDER BY f.id", (user,)):
        body = json.loads(f["body"]) if f["body"] else {}
        out.append({"case_id": f["case_id"], "verdict": f["verdict"], "when": f["wall"],
                    "stages": (body.get("scores") or {}).get("stages") or []})
    return out


def _resolved_notes(dataset: str, user: str) -> list[dict]:
    p = rstore.path(dataset)
    if not p.exists():
        return []
    rc = rstore.connect(p, readonly=True)
    try:
        return [{"incident": r["id"], "closed": r["resolved_at"], "note": r["resolution"]} for r in
                rc.execute("SELECT id, resolved_at, resolution FROM incidents WHERE user=? AND status='resolved'", (user,))]
    finally:
        rc.close()


def _labelled(dcon) -> list[dict]:
    return [{"period_id": r["period_id"], "label": int(r["label"]), "x": json.loads(r["x"]), "source": r["source"]}
            for r in dcon.execute("SELECT period_id, label, x, source FROM labelled ORDER BY id")]


def _minutes_used_today(dcon, day: str, exclude_case: str, pending: frozenset = frozenset()) -> float:
    """Analyst minutes taken today by the latest decision of every OTHER case. A case that is being re-decided in the
    same batch (pending) and has not been re-decided yet does not hold its old minutes: its new decision will."""
    rows = dcon.execute("SELECT d.case_id, d.analyst_minutes, d.day FROM decisions d JOIN (SELECT case_id, MAX(revision) AS rv "
                        "FROM decisions GROUP BY case_id) m ON m.case_id=d.case_id AND m.rv=d.revision WHERE d.case_id<>?",
                        (exclude_case,)).fetchall()
    return float(sum(r["analyst_minutes"] or 0 for r in rows if r["day"] == day and r["case_id"] not in pending))


def assess(report: dict, dataset: str, dcon, cfg: dict, now: datetime, ctx_kw: dict | None = None) -> dict:
    """Steps 2-4 for one report (no write)."""
    u = report["user"]
    ctx = context.build(u, dataset, past_verdicts=_past_verdicts(dcon, u), resolved_notes=_resolved_notes(dataset, u),
                        demo_employees=cfg.get("demo_employees"), **(ctx_kw or {}))
    prob = calibration.probability(_labelled(dcon), report)
    hyp = hypothesis.decide(report, ctx, prob["p"])
    rk = risk.compute(report, ctx, prob, cfg, now, rpolicy.load(dataset)["clocks"]["short_half_life_hours"])
    return {"report": report, "context": ctx, "hypothesis": hyp, "risk": rk}


def decide(a: dict, dataset: str, dcon, cfg: dict, now: datetime, pending: frozenset = frozenset()) -> dict:
    """Steps 1 + 5 + 7 for one assessed report (writes)."""
    rep = a["report"]
    cid = case_id_of(rep)
    day = now.strftime("%Y-%m-%d")
    cap = cfg["values"]["soc_capacity"]["analyst_minutes_per_day"]
    free = None if cap is None else cap - _minutes_used_today(dcon, day, cid, pending)
    act = action.choose(a["risk"], cfg, free)
    act["minutes_free_before"] = free
    old = dcon.execute("SELECT * FROM cases WHERE case_id=?", (cid,)).fetchone()
    rev = (old["revision"] + 1) if old else 1
    w = store.wall()
    body = {"schema": SCHEMA, "case_id": cid, "revision": rev, "decided_at": w, "dataset": dataset, "user": rep["user"],
            "incident": {"period_id": rep["period_id"], "start": rep["start"], "end": rep["end"], "open": rep["open"],
                         "days": rep["days"], "linked_risk_incidents": rep.get("incidents") or []},
            "trigger": {"report_id": rep["report_id"], "written": rep["written"]},
            "scores": {"behavior_now": rep["ba_score_now"], "behavior_peak": rep["ba_score_peak"], "model_peak": rep["model_score_peak"],
                       "drift_now": rep["drift_now"], "stages_in_order": rep["stages_in_order"],
                       "stages": [s["stage"] for s in rep.get("stages") or []], "sources": rep.get("sources") or [],
                       "first_behavior_flag": rep.get("first_ba_flag"), "first_model_flag": rep.get("first_model_flag")},
            "context": a["context"], "hypothesis": {**a["hypothesis"], "text": hypothesis.LABEL[a["hypothesis"]["label"]]},
            "risk": a["risk"], "action": act,
            "config_status": cfg["status"], "config_to_fill": cfg["to_fill"],
            "explanation": None, "explanation_status": "not written: step 6 (LLM explanation checked by a validator) is not built yet",
            "evidence": rep.get("evidence") or []}
    dcon.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?,?,?)", (cid, rev, w, day, rep["report_id"], act["chosen"],
                                                                     act.get("analyst_minutes") or 0, json.dumps(body, default=str)))
    if old:
        dcon.execute("UPDATE cases SET updated_wall=?, revision=?, incidents=?, hypothesis=?, action=?, action_status=?, risk=?, "
                     "probability=? WHERE case_id=?", (w, rev, json.dumps(rep.get("incidents") or []), a["hypothesis"]["label"],
                                                       act["chosen"], act["status"], a["risk"]["risk"], a["risk"]["probability"], cid))
    else:
        dcon.execute("INSERT INTO cases VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (cid, rep["user"], rep["period_id"], w, w, "open", rev,
                                                                           json.dumps(rep.get("incidents") or []), a["hypothesis"]["label"],
                                                                           act["chosen"], act["status"], a["risk"]["risk"], a["risk"]["probability"]))
    dcon.execute("INSERT OR REPLACE INTO consumed_reports VALUES(?,?,?,?)", (rep["report_id"], w, cid, rev))
    for step, detail in (("1 intake", {"report_id": rep["report_id"], "period_id": rep["period_id"], "new_case": not old}),
                         ("2 context", a["context"]), ("3 hypothesis", a["hypothesis"]), ("4 risk", a["risk"]),
                         ("5 action", act), ("7 output", {"outbox": f"{cid}-r{rev}.json", "config_status": cfg["status"]})):
        store.audit(dcon, cid, rev, step, detail)
    ob = store.outbox(dataset)
    ob.mkdir(parents=True, exist_ok=True)
    (ob / f"{cid}-r{rev}.json").write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    return body


def process_pending(dataset: str = "unified", now: datetime | None = None, cfg: dict | None = None, ctx_kw: dict | None = None) -> dict:
    """Handle every pending report. Within one batch the riskiest cases get the SOC capacity first (unknown risk first:
    a human must look at those)."""
    cfg = cfg or config.load()
    now = now or datetime.now()
    dcon = store.connect(store.path(dataset))
    try:
        reps = pending_reports(dataset, dcon=dcon)
        assessed = [assess(r, dataset, dcon, cfg, now, ctx_kw) for r in reps]
        assessed.sort(key=lambda a: (a["risk"]["risk"] is not None, -(a["risk"]["risk"] or 0.0)))
        out = []
        waiting = {case_id_of(a["report"]) for a in assessed}
        for a in assessed:
            waiting.discard(case_id_of(a["report"]))
            dcon.execute("BEGIN")
            try:
                out.append(decide(a, dataset, dcon, cfg, now, frozenset(waiting)))
                dcon.execute("COMMIT")
            except Exception:
                dcon.execute("ROLLBACK"); raise
    finally:
        dcon.close()
    return {"reports": len(reps), "decisions": [{"case": d["case_id"], "revision": d["revision"], "hypothesis": d["hypothesis"]["label"],
                                                 "p": d["risk"]["probability"], "risk": d["risk"]["risk"], "action": d["action"]["chosen"],
                                                 "status": d["action"]["status"]} for d in out], "config_status": cfg["status"]}


def record_feedback(dataset: str, case_id: str, verdict: str, analyst: str = "", note: str = "") -> dict:
    """An analyst's verdict (threat | benign) on a case: a past verdict for the context, and a labelled case for the
    calibration (it wins over a simulation label of the same period)."""
    if verdict not in ("threat", "benign"):
        raise ValueError("verdict must be 'threat' or 'benign'")
    dcon = store.connect(store.path(dataset))
    try:
        c = dcon.execute("SELECT * FROM cases WHERE case_id=?", (case_id,)).fetchone()
        if c is None:
            raise KeyError(case_id)
        d = json.loads(dcon.execute("SELECT body FROM decisions WHERE case_id=? AND revision=?", (case_id, c["revision"])).fetchone()[0])
        dcon.execute("BEGIN")
        dcon.execute("INSERT INTO feedback(case_id, revision, verdict, analyst, note, wall) VALUES(?,?,?,?,?,?)",
                     (case_id, c["revision"], verdict, analyst, note, store.wall()))
        x = d["risk"]["calibration_inputs"]
        dcon.execute("INSERT INTO labelled(period_id, user, label, x, source, note, wall) VALUES(?,?,?,?,?,?,?)",
                     (c["period_id"], c["user"], int(verdict == "threat"), json.dumps(x), "analyst", note, store.wall()))
        store.audit(dcon, case_id, c["revision"], "8 feedback", {"verdict": verdict, "analyst": analyst, "note": note})
        dcon.execute("COMMIT")
    finally:
        dcon.close()
    return {"case_id": case_id, "verdict": verdict}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    if a.rebuild:
        dcon = store.connect(store.path(a.dataset))
        try:
            dcon.execute("DELETE FROM consumed_reports"); store.audit(dcon, None, None, "rebuild", {"reason": "command line --rebuild"}); dcon.commit()
        finally:
            dcon.close()
    print(json.dumps(process_pending(a.dataset), indent=1, default=str))


if __name__ == "__main__":
    main()
