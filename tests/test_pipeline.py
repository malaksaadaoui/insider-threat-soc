import json
import sqlite3
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from data_agent.common.envelope import Event, make_event_id
from data_agent.common.metrics import Metrics
from data_agent.common.shipper import Shipper
from data_agent.common.spool import Spool
from data_agent.server.app import create_app

TOKEN = "t0ken"


def mk(i, **kw):
    base = dict(event_id=make_event_id("p", i), modality="logon", host="PC-1", user="ABC1234", ts_utc=datetime(2026, 1, 5, 8, i % 60, tzinfo=timezone.utc),
                activity="Logon", source="t")
    return Event(**{**base, **kw})


@pytest.fixture()
def env(tmp_path):
    app = create_app(str(tmp_path / "raw.db"), TOKEN)
    with TestClient(app, base_url="http://testserver") as client:
        spool, metrics = Spool(tmp_path / "spool.db"), Metrics()
        yield dict(app=app, client=client, spool=spool, metrics=metrics, db=tmp_path / "raw.db",
                   shipper=Shipper(spool, "http://testserver", TOKEN, "PC-1", metrics, client=client))


def count(db):
    return sqlite3.connect(db).execute("SELECT COUNT(*) FROM raw_events").fetchone()[0]


def test_end_to_end_and_duplicates(env):
    env["spool"].put([mk(i) for i in range(1, 6)])
    assert env["shipper"].flush_once() == 5 and env["spool"].size() == 0 and count(env["db"]) == 5
    env["spool"].put([mk(i) for i in range(3, 8)])                         # 3,4,5 are resent after a crash: the server ignores them
    assert env["shipper"].flush_once() == 5 and count(env["db"]) == 7


def test_bad_token_keeps_events_in_the_spool(env):
    env["spool"].put([mk(1)])
    bad = Shipper(env["spool"], "http://testserver", "wrong", "PC-1", env["metrics"], client=env["client"])
    with pytest.raises(Exception):
        bad.flush_once()
    assert env["spool"].size() == 1 and count(env["db"]) == 0


def test_invalid_event_is_rejected_but_does_not_block_the_batch(env):
    good = json.loads(mk(1).model_dump_json())
    naive = json.loads(mk(2).model_dump_json()); naive["ts_utc"] = "2026-01-05T08:00:00"
    r = env["client"].post("/ingest", json={"events": [good, naive]}, headers={"Authorization": f"Bearer {TOKEN}"}).json()
    assert (r["received"], r["inserted"], len(r["rejected"])) == (2, 1, 1)


def test_heartbeat_and_stats(env):
    env["spool"].put([mk(1)]); env["shipper"].flush_once(); env["shipper"].heartbeat()
    s = env["client"].get("/stats", headers={"Authorization": f"Bearer {TOKEN}"}).json()
    assert s["total_events"] == 1 and s["heartbeats"][0]["host"] == "PC-1" and s["by_modality_host"][0]["modality"] == "logon"

