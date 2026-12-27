"""Storage in risk.db (the other agents' tables are never written here).

recommendations   one row per recommendation: status pending -> approved / rejected, or superseded (the case changed
                  before a decision), or failed (the LLM gave no valid answer). The decision columns record who decided,
                  when, and the note.
actions           one row per action the administrator APPROVED (the Response Agent's audit log): status approved ->
                  done / dry_run / failed, with what was done or what would be done."""
from __future__ import annotations

import json

SCHEMA = """
CREATE TABLE IF NOT EXISTS recommendations(
  rec_id TEXT PRIMARY KEY, user TEXT NOT NULL, written TEXT NOT NULL, status TEXT NOT NULL, priority TEXT,
  facts_hash TEXT NOT NULL, source TEXT, body TEXT NOT NULL, decided_by TEXT, decided_at TEXT, decision_note TEXT);
CREATE INDEX IF NOT EXISTS ix_rec_user ON recommendations(user, written);
CREATE TABLE IF NOT EXISTS actions(
  action_id TEXT PRIMARY KEY, rec_id TEXT NOT NULL, user TEXT NOT NULL, action TEXT NOT NULL, kind TEXT NOT NULL,
  target TEXT, status TEXT NOT NULL, approved_by TEXT NOT NULL, approved_at TEXT NOT NULL, executed_at TEXT, result TEXT);
CREATE INDEX IF NOT EXISTS ix_act_rec ON actions(rec_id);
"""


def ensure(con) -> None:
    con.executescript(SCHEMA)


def _has(con) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE name='recommendations'").fetchone() is not None


def row(r) -> dict:
    return {**json.loads(r["body"]), "rec_id": r["rec_id"], "user": r["user"], "written": r["written"], "status": r["status"],
            "facts_hash": r["facts_hash"], "source": r["source"], "decided_by": r["decided_by"], "decided_at": r["decided_at"],
            "decision_note": r["decision_note"]}


def latest(con, user: str) -> dict | None:
    if not _has(con):
        return None
    r = con.execute("SELECT * FROM recommendations WHERE user=? ORDER BY written DESC, rowid DESC LIMIT 1", (user.upper(),)).fetchone()
    return row(r) if r else None


def get(con, rec_id: str) -> dict | None:
    if not _has(con):
        return None
    r = con.execute("SELECT * FROM recommendations WHERE rec_id=?", (rec_id,)).fetchone()
    return row(r) if r else None


def actions_of(con, rec_id: str) -> list[dict]:
    if not _has(con):
        return []
    return [{k: r[k] for k in r.keys()} | {"result": json.loads(r["result"]) if r["result"] else None}
            for r in con.execute("SELECT * FROM actions WHERE rec_id=? ORDER BY rowid", (rec_id,))]


def history(con, user: str) -> list[dict]:
    if not _has(con):
        return []
    return [{k: r[k] for k in ("rec_id", "written", "status", "priority", "decided_by", "decided_at", "decision_note")}
            for r in con.execute("SELECT * FROM recommendations WHERE user=? ORDER BY written DESC, rowid DESC", (user.upper(),))]
