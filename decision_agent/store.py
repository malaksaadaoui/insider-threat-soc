"""data/pipeline/<dataset>/decision.db (SQLite, WAL): cases, decisions, audit log, consumed reports, labelled cases,
analyst feedback. Nothing is deleted: a new decision is a new revision; the audit log is append-only and hash-chained
(each line carries the hash of the previous one, so an edited or removed line is visible: verify_audit())."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from decision_agent.config import ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases(
  case_id TEXT PRIMARY KEY, user TEXT NOT NULL, period_id TEXT NOT NULL, opened_wall TEXT NOT NULL, updated_wall TEXT NOT NULL,
  status TEXT NOT NULL, revision INTEGER NOT NULL, incidents TEXT, hypothesis TEXT, action TEXT, action_status TEXT,
  risk REAL, probability REAL);
CREATE INDEX IF NOT EXISTS ix_cases_user ON cases(user);
CREATE TABLE IF NOT EXISTS decisions(
  case_id TEXT NOT NULL, revision INTEGER NOT NULL, decided_wall TEXT NOT NULL, day TEXT NOT NULL, report_id TEXT NOT NULL,
  action TEXT NOT NULL, analyst_minutes REAL, body TEXT NOT NULL, PRIMARY KEY(case_id, revision));
CREATE TABLE IF NOT EXISTS consumed_reports(report_id TEXT PRIMARY KEY, wall TEXT NOT NULL, case_id TEXT NOT NULL, revision INTEGER);
CREATE TABLE IF NOT EXISTS audit_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, wall TEXT NOT NULL, case_id TEXT, revision INTEGER, step TEXT NOT NULL,
  detail TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS labelled(
  id INTEGER PRIMARY KEY AUTOINCREMENT, period_id TEXT NOT NULL, user TEXT NOT NULL, label INTEGER NOT NULL, x TEXT NOT NULL,
  source TEXT NOT NULL, note TEXT, wall TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS feedback(
  id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, revision INTEGER, verdict TEXT NOT NULL, analyst TEXT,
  note TEXT, wall TEXT NOT NULL);
"""


def path(dataset: str) -> Path:
    return ROOT / "data" / "pipeline" / dataset / "decision.db"


def outbox(dataset: str) -> Path:
    return ROOT / "data" / "pipeline" / dataset / "decisions" / "outbox"


def connect(p: Path | str, readonly: bool = False) -> sqlite3.Connection:
    p = Path(p)
    if readonly:
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=30, check_same_thread=False)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(p), timeout=30, check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)
    con.row_factory = sqlite3.Row
    return con


def wall() -> str:
    return datetime.now().isoformat(timespec="seconds")


def audit(con, case_id: str | None, revision: int | None, step: str, detail: dict) -> str:
    prev = con.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    prev_h = prev["hash"] if prev else "0" * 16
    w = wall()
    body = json.dumps(detail, sort_keys=True, default=str)
    h = hashlib.sha256(f"{prev_h}|{w}|{case_id}|{revision}|{step}|{body}".encode()).hexdigest()[:16]
    con.execute("INSERT INTO audit_log(wall, case_id, revision, step, detail, prev_hash, hash) VALUES(?,?,?,?,?,?,?)",
                (w, case_id, revision, step, body, prev_h, h))
    return h


def verify_audit(con) -> dict:
    prev = "0" * 16
    for r in con.execute("SELECT * FROM audit_log ORDER BY id"):
        h = hashlib.sha256(f"{prev}|{r['wall']}|{r['case_id']}|{r['revision']}|{r['step']}|{r['detail']}".encode()).hexdigest()[:16]
        if r["prev_hash"] != prev or r["hash"] != h:
            return {"ok": False, "broken_at": r["id"]}
        prev = r["hash"]
    return {"ok": True}
