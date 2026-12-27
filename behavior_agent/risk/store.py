"""data/pipeline/<dataset>/risk.db (SQLite, WAL). One writer (the engine, in the agent process); the dashboard reads it.

Nothing is ever deleted: decay changes the risk value only; incident evidence is a copy of the event as it was when added
(it stays even if the event's score changes later); every change of risk or state is in risk_log."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from behavior_agent import artifacts

SCHEMA = """
CREATE TABLE IF NOT EXISTS scored_events(
  module TEXT NOT NULL, event_id TEXT NOT NULL, user TEXT NOT NULL, ts TEXT NOT NULL, t REAL NOT NULL, day TEXT NOT NULL,
  status TEXT NOT NULL, surprise REAL, event_risk REAL, alert INTEGER, provisional INTEGER, card_source TEXT,
  top_feature TEXT, what TEXT, keys TEXT, rarity REAL, reliability REAL, contribution REAL NOT NULL,
  version TEXT NOT NULL, processed INTEGER NOT NULL DEFAULT 0, updated_wall TEXT,
  PRIMARY KEY(module, event_id));
CREATE INDEX IF NOT EXISTS ix_se_user ON scored_events(user, t);
CREATE INDEX IF NOT EXISTS ix_se_todo ON scored_events(processed);
CREATE TABLE IF NOT EXISTS event_keys(
  user TEXT NOT NULL, key TEXT NOT NULL, module TEXT NOT NULL, event_id TEXT NOT NULL, t REAL NOT NULL,
  PRIMARY KEY(module, event_id, key));
CREATE INDEX IF NOT EXISTS ix_ek ON event_keys(user, key, t);
CREATE TABLE IF NOT EXISTS risk_state(
  user TEXT PRIMARY KEY, state TEXT NOT NULL, short REAL NOT NULL, long REAL NOT NULL, at TEXT, wall TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS risk_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, user TEXT NOT NULL, at TEXT NOT NULL, wall TEXT NOT NULL, kind TEXT NOT NULL,
  module TEXT, event_id TEXT, contribution REAL, short_before REAL, short_after REAL, long_before REAL, long_after REAL,
  state_before TEXT, state_after TEXT, incident_id TEXT, reason TEXT, score_before INTEGER, score_after INTEGER,
  pressure_after REAL);
CREATE INDEX IF NOT EXISTS ix_rl_user ON risk_log(user, id);
CREATE TABLE IF NOT EXISTS incidents(
  id TEXT PRIMARY KEY, user TEXT NOT NULL, status TEXT NOT NULL, opened_at TEXT NOT NULL, opened_wall TEXT NOT NULL,
  trigger TEXT NOT NULL, reason TEXT, short_open REAL, long_open REAL, peak_long REAL, last_evidence_at TEXT,
  modules TEXT, n_evidence INTEGER DEFAULT 0, resolved_at TEXT, resolution TEXT,
  needs_finding INTEGER DEFAULT 0, finding_long REAL, finding_modules TEXT, updated_wall TEXT);
CREATE INDEX IF NOT EXISTS ix_inc_user ON incidents(user, status);
CREATE TABLE IF NOT EXISTS incident_evidence(
  incident_id TEXT NOT NULL, module TEXT NOT NULL, event_id TEXT NOT NULL, user TEXT NOT NULL, at TEXT NOT NULL,
  added_wall TEXT NOT NULL, what TEXT, surprise REAL, rarity REAL, contribution REAL, reliability REAL, top_feature TEXT,
  why TEXT, later_note TEXT, PRIMARY KEY(incident_id, module, event_id));
CREATE TABLE IF NOT EXISTS findings(
  id INTEGER PRIMARY KEY AUTOINCREMENT, incident_id TEXT NOT NULL, written TEXT NOT NULL, status TEXT NOT NULL,
  source TEXT, hash TEXT, body TEXT);
CREATE INDEX IF NOT EXISTS ix_f_inc ON findings(incident_id, id);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
-- Behavior Agent score (behavior_agent/behavior_score.py): behaviour over time, next to the event scores above.
-- ba_daily and ba_periods are recomputed from scored_events (derived, causal); ba_reports is append-only (the trigger
-- of the Decision Agent: one report per new or materially changed suspicious period).
CREATE TABLE IF NOT EXISTS ba_daily(
  user TEXT NOT NULL, day TEXT NOT NULL, evidence REAL, base_mean REAL, base_sd REAL, baseline TEXT, drift REAL,
  period_id TEXT, duration INTEGER, stages INTEGER, stage_list TEXT, sources INTEGER, source_list TEXT,
  model_peak REAL, model_score REAL, model_flag INTEGER, ba_stat REAL, ba_score REAL, ba_flag INTEGER, ba_line REAL,
  computed_wall TEXT, PRIMARY KEY(user, day));
CREATE TABLE IF NOT EXISTS ba_periods(
  period_id TEXT PRIMARY KEY, user TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL, open INTEGER NOT NULL,
  ba_score_peak REAL, ba_score_now REAL, body TEXT NOT NULL, computed_wall TEXT);
CREATE INDEX IF NOT EXISTS ix_bap_user ON ba_periods(user, start);
CREATE TABLE IF NOT EXISTS ba_reports(
  report_id TEXT PRIMARY KEY, period_id TEXT NOT NULL, user TEXT NOT NULL, written TEXT NOT NULL, hash TEXT NOT NULL,
  body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_bar_period ON ba_reports(period_id, written);
"""


def path(dataset: str) -> Path:
    return artifacts.ROOT / "data" / "pipeline" / dataset / "risk.db"


def connect(p: Path | str, readonly: bool = False) -> sqlite3.Connection:
    p = Path(p)
    if readonly:
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=30, check_same_thread=False)
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(p), timeout=30, check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)
        have = {r[1] for r in con.execute("PRAGMA table_info(risk_log)")}
        for col, typ in (("score_before", "INTEGER"), ("score_after", "INTEGER"), ("pressure_after", "REAL")):
            if col not in have:                          # risk.db made before the 0-100 score
                con.execute(f"ALTER TABLE risk_log ADD COLUMN {col} {typ}")
        have = {r[1] for r in con.execute("PRAGMA table_info(incidents)")}
        # period_id: the Behavior Agent's suspicious period behind the incident (trigger D, or an incident it confirms);
        # verdict / analyst: the administrator's decision when closing the case (incidents.VERDICTS)
        for col in ("period_id", "verdict", "analyst"):
            if col not in have:
                con.execute(f"ALTER TABLE incidents ADD COLUMN {col} TEXT")
    con.row_factory = sqlite3.Row
    return con


def get_meta(con, key: str, default=None):
    r = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(r[0]) if r else default


def set_meta(con, key: str, value) -> None:
    con.execute("INSERT INTO meta VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))
