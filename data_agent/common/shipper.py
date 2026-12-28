"""Pushes spooled events to the server in batches, and sends a heartbeat. Never drops an event on failure: it retries with backoff."""
from __future__ import annotations

import json
import logging
import threading

import httpx

from data_agent.common.metrics import Metrics
from data_agent.common.spool import Spool

log = logging.getLogger("shipper")


class Shipper:
    def __init__(self, spool: Spool, server_url: str, token: str, host: str, metrics: Metrics, batch: int = 500,
                 client: httpx.Client | None = None) -> None:
        self.spool, self.url, self.host, self.metrics, self.batch = spool, server_url.rstrip("/"), host, metrics, batch
        self.client = client or httpx.Client(timeout=15.0)
        self.headers = {"Authorization": f"Bearer {token}"}

    def flush_once(self) -> int:
        """Send one batch. Returns the number of events acknowledged (0 = nothing to send). Raises on transport/auth errors (spool untouched)."""
        rows = self.spool.peek(self.batch)
        if not rows:
            return 0
        events = [json.loads(body) for _, body in rows]
        r = self.client.post(f"{self.url}/ingest", json={"events": events}, headers=self.headers)
        r.raise_for_status()
        reply = r.json()
        for bad in reply.get("rejected", []):          # invalid events are acknowledged anyway, otherwise they would block the queue forever
            log.error("server rejected %s: %s", bad.get("event_id"), bad.get("error"))
            self.metrics.inc("rejected_by_server")
        self.spool.ack([seq for seq, _ in rows])
        self.metrics.inc("shipped", len(rows))
        return len(rows)

    def heartbeat(self) -> None:
        snap = self.metrics.snapshot()
        body = {"host": self.host, "spool_size": self.spool.size(), "dropped": self.spool.dropped(), **snap}
        self.client.post(f"{self.url}/heartbeat", json=body, headers=self.headers).raise_for_status()

    def run_forever(self, stop: threading.Event, interval: float = 2.0, heartbeat_every: float = 30.0) -> None:
        backoff, since_hb = interval, heartbeat_every      # send a heartbeat right away
        while not stop.is_set():
            try:
                sent = self.flush_once()
                backoff = interval
                since_hb += interval
                if since_hb >= heartbeat_every:
                    self.heartbeat(); since_hb = 0.0
                if sent == 0:
                    stop.wait(interval)
            except (httpx.HTTPError, OSError) as e:
                log.warning("server not reachable (%s); retry in %.0fs, %d events wait in the spool", e, backoff, self.spool.size())
                stop.wait(backoff)
                backoff = min(backoff * 2, 60.0)
