"""Incidents: one per suspicious activity of one employee. They stay open until the administrator closes them; new linked
evidence is added to the open incident instead of opening a new one. Evidence is copied in when added and never removed."""
from __future__ import annotations

import json
from datetime import datetime

# The administrator's decision when closing a case. Stored with the incident: the labels the thresholds can later be
# calibrated on (risk/evaluate.py) and what a future Decision Agent learns from.
VERDICTS = {
    "threat": "Threat confirmed",
    "benign": "Benign - explained",
    "false_positive": "False positive",
    "watch": "Keep watching",
}


def wall() -> str:
    return datetime.now().isoformat(timespec="seconds")


def open_incidents(con, user: str) -> list:
    return con.execute("SELECT * FROM incidents WHERE user=? AND status='open' ORDER BY opened_at", (user,)).fetchall()


def member_map(con, user: str) -> dict:
    """(module, event_id) -> id of the OPEN incident it belongs to."""
    rows = con.execute("SELECT ie.module, ie.event_id, ie.incident_id FROM incident_evidence ie JOIN incidents i ON i.id = ie.incident_id "
                       "WHERE i.user=? AND i.status='open' ORDER BY i.opened_at", (user,)).fetchall()
    out = {}
    for m, e, i in rows:
        out.setdefault((m, e), i)
    return out


def resolved_members(con, user: str) -> set:
    rows = con.execute("SELECT ie.module, ie.event_id FROM incident_evidence ie JOIN incidents i ON i.id = ie.incident_id "
                       "WHERE i.user=? AND i.status='resolved'", (user,)).fetchall()
    return {(m, e) for m, e in rows}


def create(con, user: str, at: str, condition: dict, a: dict) -> str:
    day = at[:10].replace("-", "")
    n = con.execute("SELECT COUNT(*) FROM incidents WHERE user=? AND id LIKE ?", (user, f"INC-{day}-{user}-%")).fetchone()[0]
    iid = f"INC-{day}-{user}-{n + 1}"
    con.execute("INSERT INTO incidents(id, user, status, opened_at, opened_wall, trigger, reason, short_open, long_open, peak_long, "
                "last_evidence_at, modules, n_evidence, needs_finding, updated_wall) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0,0,?)",
                (iid, user, "open", at, wall(), condition["condition"], condition["why"], a["short"], a["long"], a["long"], at, "[]", wall()))
    return iid


def attach(con, iid: str, rows: list, why: str) -> int:
    """rows: scored_events rows. Returns how many were new in the incident."""
    n = 0
    for r in rows:
        cur = con.execute("INSERT INTO incident_evidence VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,NULL) ON CONFLICT DO NOTHING",
                          (iid, r["module"], r["event_id"], r["user"], r["ts"], wall(), r["what"], r["surprise"], r["rarity"],
                           r["contribution"], r["reliability"], r["top_feature"], why))
        n += cur.rowcount
    return n


def refresh(con, iid: str, a: dict, recent: bool, pol: dict) -> None:
    """Update counts, sources, peak risk; ask for a (new) AI finding when the incident is new or meaningfully changed."""
    inc = con.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
    ev = con.execute("SELECT module, at FROM incident_evidence WHERE incident_id=?", (iid,)).fetchall()
    mods = sorted({m for m, _ in ev})
    last = max((t for _, t in ev), default=inc["last_evidence_at"])
    need = inc["needs_finding"]
    if recent:
        old_mods = set(json.loads(inc["finding_modules"] or "[]"))
        first = inc["finding_long"] is None
        grew = inc["finding_long"] is not None and a["long"] >= pol["investigation"]["rise_ratio"] * max(inc["finding_long"], 1e-9)
        if first or grew or (old_mods and not set(mods) <= old_mods):
            need = 1
    con.execute("UPDATE incidents SET modules=?, n_evidence=?, last_evidence_at=?, peak_long=MAX(COALESCE(peak_long,0), ?), "
                "needs_finding=?, updated_wall=? WHERE id=?", (json.dumps(mods), len(ev), last, a["long"], need, wall(), iid))


def resolve(con, iid: str, note: str, verdict: str | None = None, analyst: str | None = None) -> dict:
    inc = con.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
    if inc is None:
        raise KeyError(iid)
    if verdict is not None and verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r} (one of {', '.join(VERDICTS)})")
    if inc["status"] != "open":
        return dict(inc)
    now = wall()
    con.execute("UPDATE incidents SET status='resolved', resolved_at=?, resolution=?, verdict=?, analyst=?, needs_finding=0, "
                "updated_wall=? WHERE id=?", (now, note or "", verdict, analyst, now, iid))
    said = f"{VERDICTS[verdict]}: " if verdict else ""
    con.execute("INSERT INTO risk_log(user, at, wall, kind, incident_id, reason) VALUES(?,?,?,?,?,?)",
                (inc["user"], now, now, "incident closed", iid, f"closed by {analyst or 'the administrator'}: {said}{note or 'no note'}"))
    return dict(con.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone())


def sustained_reason(p: dict) -> str:
    """Why a Behavior Agent period opens (or confirms) an incident, in words."""
    stages = " -> ".join(s["stage"] for s in p.get("stages", [])) or "no stage"
    return (f"sustained behaviour: {p['days']} days above the employee's own usual level, stages {stages}, "
            f"{len(p.get('sources', []))} source(s)")


def create_sustained(con, p: dict, a: dict, evidence_rows: list) -> str:
    """Trigger D: the Behavior Agent's suspicious period opens an incident (the employee had no open one)."""
    at = f"{p.get('first_ba_flag') or p['end']} 23:59:59"
    iid = create(con, p["user"], at, {"condition": "D", "why": sustained_reason(p)}, a)
    con.execute("UPDATE incidents SET period_id=?, needs_finding=1 WHERE id=?", (p["period_id"], iid))
    attach(con, iid, evidence_rows, "condition D: evidence of the Behavior Agent's suspicious period")
    ev = con.execute("SELECT module, at FROM incident_evidence WHERE incident_id=?", (iid,)).fetchall()
    con.execute("UPDATE incidents SET modules=?, n_evidence=?, last_evidence_at=? WHERE id=?",
                (json.dumps(sorted({m for m, _ in ev})), len(ev), max((t for _, t in ev), default=at), iid))
    con.execute("INSERT INTO risk_log(user, at, wall, kind, incident_id, reason) VALUES(?,?,?,?,?,?)",
                (p["user"], at, wall(), "incident opened", iid, f"condition D: {sustained_reason(p)}"))
    return iid
