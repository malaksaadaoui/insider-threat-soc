"""Thread-safe counters. The heartbeat sends them, so a silent agent can be told apart from a quiet day."""
from __future__ import annotations

import threading
import time
from collections import Counter


class Metrics:
    def __init__(self) -> None:
        self._c: Counter = Counter()
        self._lock = threading.Lock()
        self.started = time.time()
        self.last_event_ts: dict[str, float] = {}

    def inc(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._c[key] += n

    def touch(self, modality: str) -> None:
        with self._lock:
            self.last_event_ts[modality] = time.time()

    def snapshot(self) -> dict:
        with self._lock:
            return {"counters": dict(self._c), "last_event_age_s": {k: round(time.time() - v, 1) for k, v in self.last_event_ts.items()},
                    "uptime_s": round(time.time() - self.started, 1)}
