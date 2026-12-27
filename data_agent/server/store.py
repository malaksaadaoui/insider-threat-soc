"""Raw event store (SQLite). Same SQL works on PostgreSQL later (INSERT ... ON CONFLICT DO NOTHING).
Ground truth (attack labels) must NEVER live in this database: keep it in a separate file/schema the model service cannot read."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from data_agent.common.envelope import Event

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_events(
  event_id TEXT PRIMARY KEY, modality TEXT NOT NULL, host TEXT NOT NULL, user TEXT NOT NULL, ts_utc TEXT NOT NULL,
  activity TEXT NOT NULL, source TEXT NOT NULL, payload TEXT NOT NULL, schema_version INTEGER NOT NULL,
  agent_version TEXT, collected_at_utc TEXT, received_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS ix_raw_mod_ts ON raw_events(modality, ts_utc);
CREATE INDEX IF NOT EXISTS ix_raw_user ON raw_events(user, ts_utc);
CREATE TABLE IF NOT EXISTS heartbeats(
  id INTEGER PRIMARY KEY AUTOINCREMENT, host TEXT NOT NULL, received_at REAL NOT NULL, spool_size INTEGER, dropped INTEGER, body TEXT);
CREATE INDEX IF NOT EXISTS ix_hb_host ON heartbeats(host, received_at);
"""


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()
        with self.lock:
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.executescript(SCHEMA)

    def insert_events(self, events: list[Event]) -> int:
        """Returns how many were NEW (duplicates are ignored)."""
        now = time.time()
        rows = [(e.event_id, e.modality, e.host, e.user, e.ts_utc.isoformat(), e.activity, e.source, json.dumps(e.payload, default=str),
                 e.schema_version, e.agent_version, e.collected_at_utc.isoformat(), now) for e in events]
        with self.lock:
            self.db.execute("BEGIN")
            before = self.db.total_changes
            self.db.executemany("INSERT INTO raw_events VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(event_id) DO NOTHING", rows)
            inserted = self.db.total_changes - before
            self.db.execute("COMMIT")
        return inserted

    def add_heartbeat(self, host: str, spool_size: int, dropped: int, body: dict) -> None:
        with self.lock:
            self.db.execute("INSERT INTO heartbeats(host, received_at, spool_size, dropped, body) VALUES(?,?,?,?,?)",
                            (host.upper(), time.time(), spool_size, dropped, json.dumps(body)))

    def stats(self) -> dict:
        with self.lock:
            by_mod = [dict(modality=m, host=h, events=n, first=a, last=b) for m, h, n, a, b in self.db.execute(
                "SELECT modality, host, COUNT(*), MIN(ts_utc), MAX(ts_utc) FROM raw_events GROUP BY modality, host ORDER BY host, modality")]
            hb = [dict(host=h, age_s=round(time.time() - t, 1), spool_size=s, dropped=d) for h, t, s, d in self.db.execute(
                "SELECT host, MAX(received_at), spool_size, dropped FROM heartbeats GROUP BY host")]
            total = self.db.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0]
        return {"total_events": total, "by_modality_host": by_mod, "heartbeats": hb}

    def close(self) -> None:
        with self.lock:
            self.db.close()
