"""The Response Agent: execute approved actions, one by one, and record what was done (audit log).

Gate (checked here, at execution time, whatever called it):
  * the action row exists with status 'approved' (written only by an administrator's approval)
  * its recommendation has status 'approved'
  * the action is one of that recommendation's actions, with the same target
Anything else is refused and nothing runs."""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from datetime import datetime

from behavior_agent import artifacts
from behavior_agent.risk import engine, store as rstore
from decision_agent import store

ROOT = artifacts.ROOT
WATCHLIST = """CREATE TABLE IF NOT EXISTS watchlist(user TEXT PRIMARY KEY, since TEXT NOT NULL, rec_id TEXT NOT NULL, by TEXT NOT NULL)"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------------ executors
def _preserve_evidence(con, a: dict, dataset: str) -> tuple[str, dict]:
    """A copy of the case's evidence (incident evidence rows) and of the employee's raw events over the same period,
    in data/evidence/<dataset>/<rec_id>/, with the SHA-256 of each file (to show later that they did not change)."""
    out = ROOT / "data" / "evidence" / dataset / a["rec_id"]
    out.mkdir(parents=True, exist_ok=True)
    ev = [dict(r) for r in con.execute("SELECT e.* FROM incident_evidence e JOIN incidents i ON i.id=e.incident_id "
                                       "WHERE i.user=? AND i.status='open' ORDER BY e.at", (a["user"],))]
    (out / "evidence.json").write_text(json.dumps(ev, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    n_raw = 0
    raw_db = ROOT / "data" / "raw_events.db"
    if ev and raw_db.exists():
        lo = min(e["at"] for e in ev)[:10]
        rc = sqlite3.connect(f"file:{raw_db}?mode=ro", uri=True)
        try:
            rows = rc.execute("SELECT event_id, modality, host, user, ts_utc, activity, payload FROM raw_events "
                              "WHERE upper(user)=? AND ts_utc >= ? ORDER BY ts_utc", (a["user"], lo)).fetchall()
        finally:
            rc.close()
        with open(out / "raw_events.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["event_id", "modality", "host", "user", "ts_utc", "activity", "payload"]); w.writerows(rows)
        n_raw = len(rows)
    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.suffix in (".json", ".csv") and p.name != "sha256.json"}
    (out / "sha256.json").write_text(json.dumps(sums, indent=1), encoding="utf-8")
    return "done", {"folder": str(out.relative_to(ROOT)), "evidence_rows": len(ev), "raw_events": n_raw, "sha256": sums}


def _watchlist(con, a: dict, dataset: str) -> tuple[str, dict]:
    con.execute(WATCHLIST)
    con.execute("INSERT INTO watchlist VALUES(?,?,?,?) ON CONFLICT(user) DO UPDATE SET since=excluded.since, rec_id=excluded.rec_id, by=excluded.by",
                (a["user"], _now(), a["rec_id"], a["approved_by"]))
    return "done", {"watchlist": a["user"], "note": "shown on the dashboard; every new unusual event of this employee is listed first"}


def _human_task(con, a: dict, dataset: str) -> tuple[str, dict]:
    """A task for a person, written to data/notifications/<dataset>.jsonl (no mail server is configured: deliver it yourself)."""
    p = ROOT / "data" / "notifications" / f"{dataset}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    msg = {"at": _now(), "action": a["action"], "employee": a["user"], "recommendation": a["rec_id"], "approved_by": a["approved_by"]}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(msg, ensure_ascii=False) + "\n")
    return "task", {"recorded_in": str(p.relative_to(ROOT)), "note": "a person does it; no message is sent automatically"}


def _dry_run(command: str, rollback: str):
    def run(con, a: dict, dataset: str) -> tuple[str, dict]:
        t = a["target"]
        return "dry_run", {"would_run": command.format(t=t), "rollback": rollback.format(t=t),
                           "note": "dry-run: nothing was changed. Real execution of containment is not enabled in this version."}
    return run


EXECUTORS = {
    "preserve_evidence": _preserve_evidence,
    "increase_monitoring": _watchlist,
    "review_case": _human_task, "notify_security": _human_task, "inform_manager": _human_task,
    "block_usb_storage": _dry_run(r'reg add "\\{t}\HKLM\SYSTEM\CurrentControlSet\Services\USBSTOR" /v Start /t REG_DWORD /d 4 /f',
                                  r'reg add "\\{t}\HKLM\SYSTEM\CurrentControlSet\Services\USBSTOR" /v Start /t REG_DWORD /d 3 /f'),
    "block_domain": _dry_run("add '{t}' (and *.{t}) to the web proxy and mail gateway block lists",
                             "remove '{t}' from the web proxy and mail gateway block lists"),
    "suspend_account": _dry_run("Disable-ADAccount -Identity {t}", "Enable-ADAccount -Identity {t}"),
}


# ------------------------------------------------------------------------------------------------ the gate
def execute(con, action_id: str, dataset: str) -> dict:
    a = con.execute("SELECT * FROM actions WHERE action_id=?", (action_id,)).fetchone()
    if a is None:
        raise PermissionError(f"{action_id}: no such approved action")
    a = dict(a)
    if a["status"] != "approved":
        raise PermissionError(f"{action_id} is {a['status']}: only an approved action that has not run yet can run")
    rec = store.get(con, a["rec_id"])
    if rec is None or rec["status"] != "approved":
        raise PermissionError(f"{action_id}: its recommendation is not approved")
    if not any(x["id"] == a["action"] and x["target"] == a["target"] for x in rec["actions"]):
        raise PermissionError(f"{action_id}: not one of the recommendation's actions")
    try:
        status, result = EXECUTORS[a["action"]](con, a, dataset)
    except Exception as e:
        status, result = "failed", {"error": str(e)[:300]}
    con.execute("UPDATE actions SET status=?, executed_at=?, result=? WHERE action_id=?",
                (status, _now(), json.dumps(result, ensure_ascii=False, default=str), action_id))
    return {"action_id": action_id, "action": a["action"], "target": a["target"], "status": status, "result": result}


def execute_approved(dataset: str, rec_id: str) -> list[dict]:
    """Run every approved, not yet run action of an approved recommendation."""
    with engine.LOCK:
        con = rstore.connect(rstore.path(dataset))
        try:
            store.ensure(con)
            ids = [r[0] for r in con.execute("SELECT action_id FROM actions WHERE rec_id=? AND status='approved' ORDER BY rowid", (rec_id,))]
            out = [execute(con, i, dataset) for i in ids]
            con.commit()
            return out
        finally:
            con.close()


def watchlist(con) -> dict:
    if not con.execute("SELECT 1 FROM sqlite_master WHERE name='watchlist'").fetchone():
        return {}
    return {r["user"]: {"since": r["since"], "rec_id": r["rec_id"], "by": r["by"]} for r in con.execute("SELECT * FROM watchlist")}
