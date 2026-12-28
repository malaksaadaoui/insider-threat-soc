from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from data_agent.common.envelope import Event, make_event_id
from data_agent.common.spool import Spool


def ev(i=1, **kw):
    base = dict(event_id=make_event_id("t", i), modality="logon", host="pc-1", user=" abc1234 ", ts_utc=datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc),
                activity="Logon", source="t")
    return Event(**{**base, **kw})


def test_ids_are_deterministic_and_distinct():
    assert make_event_id("a", 1) == make_event_id("a", 1)
    assert make_event_id("a", 1) != make_event_id("a", 2)
    assert make_event_id("a", "b") != make_event_id("ab", "")


def test_normalisation_and_time_zone():
    e = ev(ts_utc=datetime(2026, 1, 5, 9, 0, tzinfo=timezone(timedelta(hours=1))))
    assert (e.host, e.user) == ("PC-1", "ABC1234")
    assert e.ts_utc == datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc) and e.ts_utc.utcoffset() == timedelta(0)


def test_naive_time_and_bad_activity_are_refused():
    with pytest.raises(ValidationError):
        ev(ts_utc=datetime(2026, 1, 5, 8, 0))
    with pytest.raises(ValidationError):
        ev(activity="Connect")                      # a device activity on a logon event
    with pytest.raises(ValidationError):
        ev(user="  ")


def test_spool_roundtrip_dedup_and_restart(tmp_path):
    p = tmp_path / "s.db"
    s = Spool(p)
    assert s.put([ev(1), ev(2)]) == 2
    assert s.put([ev(2), ev(3)]) == 1              # event 2 is already queued
    s.close()
    s = Spool(p)                                    # survives a restart
    rows = s.peek(10)
    assert [r[0] for r in rows] == sorted(r[0] for r in rows) and len(rows) == 3
    s.ack([rows[0][0], rows[1][0]])
    assert s.size() == 1


def test_spool_cap_drops_oldest_and_counts(tmp_path):
    s = Spool(tmp_path / "s.db", max_rows=3)
    s.put([ev(i) for i in range(1, 6)])
    assert s.size() == 3 and s.dropped() == 2
    ids = [Event.model_validate_json(b).event_id for _, b in s.peek(10)]
    assert ids == [make_event_id("t", i) for i in (3, 4, 5)]      # the newest survive
