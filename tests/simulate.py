"""Synthetic employees: a few months of logon / device / file events in the CERT date range, built as real Event objects.
Used by the tests (and handy to fill a demo database).   python -m tests.simulate data/demo.db"""
from __future__ import annotations

import random
import sys
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from data_agent.common.envelope import Event, make_event_id

LOCAL = ZoneInfo("Europe/Paris")


def _utc(d: date, hour: float):
    t = datetime(d.year, d.month, d.day, tzinfo=LOCAL) + timedelta(hours=hour)
    return t.astimezone(ZoneInfo("UTC"))


def make_events(n_users: int = 4, start: date = date(2010, 9, 1), end: date = date(2011, 3, 31), seed: int = 7) -> list[Event]:
    rnd, out, n = random.Random(seed), [], 0

    def ev(modality, host, user, ts, activity, source, payload=None):
        nonlocal n
        n += 1
        out.append(Event(event_id=make_event_id("sim", n), modality=modality, host=host, user=user, ts_utc=ts, activity=activity, source=source, payload=payload or {}))

    users = [(f"SIM{i:04d}", f"PC-{1000 + i}") for i in range(n_users)]
    d = start
    while d <= end:
        if d.weekday() < 5:
            for user, pc in users:
                t_in = 8 + rnd.random() * 1.5
                t_out = 16.5 + rnd.random() * 2
                ev("logon", pc, user, _utc(d, t_in), "Logon", "sim", {"logon_type": 2})
                if rnd.random() < 0.35:                       # a USB session with a few file events
                    a = t_in + 1 + rnd.random() * 5
                    ev("device", pc, user, _utc(d, a), "Connect", "sim", {"drive": "E:"})
                    for k in range(rnd.randint(1, 4)):
                        act = rnd.choice(["File Write", "File Open", "File Write"])
                        ev("file", pc, user, _utc(d, a + 0.01 * (k + 1)), act, "sim",
                           {"path": rf"E:\{user}\doc{rnd.randint(1, 60)}.{rnd.choice(['docx', 'xlsx', 'pdf'])}", "process": rnd.choice(["explorer.exe", "winword.exe"]),
                            "to_removable": act == "File Write", "from_removable": act == "File Open"})
                    ev("device", pc, user, _utc(d, a + 0.4), "Disconnect", "sim", {"drive": "E:"})
                ev("logon", pc, user, _utc(d, t_out), "Logoff", "sim", {"logon_type": 2})
        d += timedelta(days=1)
    return out


if __name__ == "__main__":
    from data_agent.server.store import Store
    s = Store(sys.argv[1] if len(sys.argv) > 1 else "data/demo.db")
    evs = make_events()
    print(len(evs), "events,", s.insert_events(evs), "inserted")
