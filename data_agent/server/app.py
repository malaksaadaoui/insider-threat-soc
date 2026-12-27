"""Ingest API.   INGEST_TOKEN=... RAW_DB=data/raw_events.db uvicorn data_agent.server.app:app --host 0.0.0.0 --port 8000"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ValidationError

from data_agent.common.envelope import Event
from .store import Store


class IngestBody(BaseModel):
    events: list[dict[str, Any]]            # validated one by one, so one bad event does not block the batch


class HeartbeatBody(BaseModel):
    host: str
    spool_size: int = 0
    dropped: int = 0
    counters: dict[str, int] = {}
    last_event_age_s: dict[str, float] = {}
    uptime_s: float = 0


def create_app(db_path: str | None = None, token: str | None = None) -> FastAPI:
    token = token or os.environ.get("INGEST_TOKEN", "")
    db_path = db_path or os.environ.get("RAW_DB", "data/raw_events.db")
    if not token:
        raise RuntimeError("set INGEST_TOKEN (shared secret between the agents and this server)")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = Store(db_path)
        yield
        app.state.store.close()

    app = FastAPI(title="insider-agent ingest", lifespan=lifespan)

    def auth(authorization: str = Header(default="")) -> None:
        if authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="bad token")

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/ingest", dependencies=[Depends(auth)])
    def ingest(body: IngestBody):
        good, rejected = [], []
        for raw in body.events:
            try:
                good.append(Event.model_validate(raw))
            except ValidationError as e:
                rejected.append({"event_id": raw.get("event_id"), "error": e.errors(include_url=False)[0]["msg"] if e.errors() else str(e)})
        inserted = app.state.store.insert_events(good) if good else 0
        return {"received": len(body.events), "inserted": inserted, "duplicates": len(good) - inserted, "rejected": rejected}

    @app.post("/heartbeat", dependencies=[Depends(auth)])
    def heartbeat(body: HeartbeatBody):
        app.state.store.add_heartbeat(body.host, body.spool_size, body.dropped, body.model_dump())
        return {"ok": True}

    @app.get("/stats", dependencies=[Depends(auth)])
    def stats():
        return app.state.store.stats()

    return app


def __getattr__(name: str):               # `uvicorn data_agent.server.app:app` builds the app lazily from the environment
    if name == "app":
        return create_app()
    raise AttributeError(name)
