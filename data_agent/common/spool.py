"""Durable local queue (SQLite). An event is written here BEFORE the OS bookmark moves on and is deleted only after the server acknowledged it
(at-least-once delivery; the server removes duplicates by event_id)."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Iterable

from data_agent.common.envelope import Event


class Spool:
    def __init__(self, path: str | Path, max_rows: int = 200_000) -> None:
        self.path, self.max_rows = Path(path), max_rows
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("CREATE TABLE IF NOT EXISTS queue(seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL, body TEXT NOT NULL)")
            self._db.execute("CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v INTEGER NOT NULL)")
            self._db.execute("INSERT OR IGNORE INTO meta VALUES('dropped', 0)")

    def put(self, events: Iterable[Event]) -> int:
        rows = [(e.event_id, e.model_dump_json()) for e in events]
        if not rows:
            return 0
        with self._lock:
            self._db.execute("BEGIN")
            before = self._db.total_changes
            self._db.executemany("INSERT OR IGNORE INTO queue(event_id, body) VALUES(?, ?)", rows)
            added = self._db.total_changes - before
            over = self._db.execute("SELECT COUNT(*) FROM queue").fetchone()[0] - self.max_rows
            if over > 0:      # cap reached: drop the OLDEST rows, but count them so the heartbeat reports the loss
                self._db.execute("DELETE FROM queue WHERE seq IN (SELECT seq FROM queue ORDER BY seq LIMIT ?)", (over,))
                self._db.execute("UPDATE meta SET v = v + ? WHERE k='dropped'", (over,))
            self._db.execute("COMMIT")
        return added

    def peek(self, n: int = 500) -> list[tuple[int, str]]:
        with self._lock:
            return list(self._db.execute("SELECT seq, body FROM queue ORDER BY seq LIMIT ?", (n,)))

    def ack(self, seqs: list[int]) -> None:
        if seqs:
            with self._lock:
                self._db.executemany("DELETE FROM queue WHERE seq=?", [(s,) for s in seqs])

    def size(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM queue").fetchone()[0]

    def dropped(self) -> int:
        with self._lock:
            return self._db.execute("SELECT v FROM meta WHERE k='dropped'").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()
