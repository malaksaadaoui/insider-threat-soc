"""Continuous simulated population: all employees generated day by day together, 3–4 scenarios spread over each
timeline, coherent sessions, real-time release, resumable state, and the route into the one shared dataset."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from data_agent.synthetic import population_agent
from behavior_agent.simulate.population import BENIGN, MIN_HISTORY_BEFORE_ATTACK, Population
from behavior_agent.simulate.generator import SCENARIOS
from data_agent.export.to_cert_csv import SYNTH_USER, default_labels_path, export
from data_agent.server.store import Store
from data_agent.common.envelope import Event
from data_agent.common.spool import Spool

START = "2026-09-07"
T0 = datetime.fromisoformat(START).replace(tzinfo=timezone.utc)


def pop(**k):
    return Population(start=START, **{"history_days": 60, "period_days": 120, **k})


def frame(events):
    return pd.DataFrame([{"event_id": e.event_id, "m": e.modality, "user": e.user, "pc": e.host, "ts": e.ts_utc,
                          "activity": e.activity, "label": e.payload["_label"], "scenario": e.payload["_scenario"],
                          "logon_type": e.payload.get("logon_type"), "drive": e.payload.get("drive"),
                          "rem": bool(e.payload.get("to_removable") or e.payload.get("from_removable"))} for e in events])


@pytest.fixture(scope="module")
def full():
    p = pop()
    return p, frame(p.advance(T0 + timedelta(days=120)))


def test_four_employees_each_with_its_own_identity(full):
    p, df = full
    assert sorted(df["user"].unique()) == ["EMP001", "EMP002", "EMP003", "EMP004"]
    assert (df.groupby("user")["pc"].nunique() == 1).all() and df["pc"].nunique() == 4
    assert df["event_id"].is_unique and df["ts"].is_monotonic_increasing


def test_continuous_activity_for_every_employee(full):
    _, df = full
    days = df.assign(d=df["ts"].dt.date).groupby("user")["d"].agg(["min", "max", "nunique"])
    assert (days["min"] <= (T0 + timedelta(days=3)).date()).all()          # everyone from the start
    assert (days["max"] >= (T0 + timedelta(days=116)).date()).all()        # ... to the end
    assert (days["nunique"] >= 60).all()                                   # working days, not a burst
    weekly = df.assign(w=df["ts"].dt.isocalendar().week).groupby(["user", "w"]).size()
    assert weekly.groupby("user").size().min() >= 15                        # active in (almost) every week


def test_three_or_four_scenarios_spread_over_each_timeline(full):
    p, df = full
    s = p.schedule()
    for user, g in s.groupby("user"):
        assert 3 <= len(g) <= 4
        assert g["start_day"].is_unique and g["start_day"].diff().dropna().min() >= 3   # never on the same day
        for e in p.employees:
            if e.user == user:
                spans = [set(pl.days) for pl in e.plans]
                assert all(not (a & b) for i, a in enumerate(spans) for b in spans[i + 1:])
    att = s[s["kind"] == "attack"]
    assert len(att) == 2 and att["user"].nunique() == 2                      # 2 insiders of 4
    assert (att["start_day"] >= MIN_HISTORY_BEFORE_ATTACK).all()
    assert set(s["scenario"]) <= set(BENIGN) | set(SCENARIOS)
    for sc in s["scenario"]:                                                 # every scenario leaves events
        assert (df["scenario"] == sc).any(), sc
    for user in att["user"]:
        assert (df[(df["user"] == user)]["label"] == "malicious").any()
    benign_only = set(df["user"]) - set(att["user"])
    assert (df[df["user"].isin(benign_only)]["label"] == "normal").all()


def test_scenarios_unfold_over_several_days(full):
    _, df = full
    multi = df[df["scenario"] != "routine"].assign(d=df["ts"].dt.date).groupby(["user", "scenario"])["d"].nunique()
    assert (multi > 1).sum() >= 4


def test_sessions_are_coherent_per_employee(full):
    _, df = full
    for user, g in df.groupby("user"):
        open_, conn = False, None
        for r in g.itertuples():
            if r.m == "logon":
                if r.activity == "Logoff":
                    assert open_, f"{user}: Logoff without session at {r.ts}"
                    open_ = False
                else:
                    assert (not open_) or r.logon_type == 7, f"{user}: Logon while open at {r.ts}"
                    open_ = True
            else:
                assert open_, f"{user}: {r.m} outside a session at {r.ts}"
                if r.m == "device":
                    conn = r.drive if r.activity == "Connect" else None
                elif r.m == "file" and r.rem:
                    assert conn == r.drive


def test_habits_change_over_time(full):
    p, df = full
    lg = df[(df["m"] == "logon") & (df["activity"] == "Logon")].assign(d=df["ts"].dt.date)
    first = lg.groupby(["user", "d"])["ts"].min()
    mins = first.dt.hour * 60 + first.dt.minute
    early, late = mins.groupby("user").apply(lambda s: s.iloc[:20].median()), mins.groupby("user").apply(lambda s: s.iloc[-20:].median())
    assert ((early - late).abs() > 0).all()
    for e in p.employees:                                                     # a new project is a lasting change
        assert len(e.projects) == 3 + sum(pl.scenario == "B3_new_project" for pl in e.plans)


def test_real_time_release_and_step_equivalence():
    a, b = pop(), pop()
    now = T0 + timedelta(days=20, hours=10, minutes=17)
    big = a.advance(now)
    assert all(e.ts_utc <= now for e in big) and all(e.ts_utc > now for e in a.buffer)
    small, t = [], T0
    while t < now:
        t = min(now, t + timedelta(hours=7))
        small += b.advance(t)
    assert [e.event_id for e in small] == [e.event_id for e in big]
    assert a.next_day == 21                                                   # today has begun -> generated, partly buffered


def test_resume_after_restart(tmp_path):
    a = pop()
    one = a.advance(T0 + timedelta(days=30))
    b = pop()
    part = b.advance(T0 + timedelta(days=12))
    b.save(tmp_path / "s.pkl")
    c = Population.load(tmp_path / "s.pkl")
    part += c.advance(T0 + timedelta(days=30))
    assert [e.event_id for e in part] == [e.event_id for e in one]


def test_population_agent_writes_to_the_spool(tmp_path):
    sp = Spool(tmp_path / "spool.db")
    p = pop()
    n = population_agent.step(p, sp, T0 + timedelta(days=5))
    assert n > 0 and sp.size() == n
    assert population_agent.step(p, sp, T0 + timedelta(days=5)) == 0          # nothing new until time passes
    sp.close()


def test_population_in_the_shared_dataset(tmp_path):
    p = pop()
    sim = p.advance(T0 + timedelta(days=40))
    ts = T0 + timedelta(days=10, hours=9)
    real = [Event(event_id=f"real{i:06d}", modality="file", host="SARTHARION", user="USER", ts_utc=ts + timedelta(minutes=i),
                  activity="File Write", source="watchdog", payload={"path": rf"C:\Users\User\Desktop\r{i}.txt"}) for i in range(5)]
    llm = [Event(event_id=f"llm{i:06d}", modality="file", host="SARTHARION", user="USER", ts_utc=ts + timedelta(minutes=30 + i),
                 activity="File Write", source="llm_agent:test", payload={"path": rf"C:\Users\USER\Documents\l{i}.docx",
                                                                          "_synthetic": True, "_label": "normal", "_scenario": "x"})
           for i in range(3)]
    st = Store(tmp_path / "raw.db"); st.insert_events(sim + real + llm); st.close()
    export(tmp_path / "raw.db", tmp_path / "cert", "UTC", dataset="unified")
    f = pd.read_csv(tmp_path / "cert" / "file.csv", dtype=str, keep_default_na=False)
    assert {"EMP001", "EMP002", "EMP003", "EMP004", "USER", SYNTH_USER} == set(f["user"])   # population keeps its ids
    assert len(f[f["user"] == "USER"]) == 5                                  # the real person: real events only
    lab = pd.read_csv(default_labels_path(tmp_path / "cert"))
    assert set(lab["user"]) == {"EMP001", "EMP002", "EMP003", "EMP004", SYNTH_USER}
    assert len(lab) == len(sim) + len(llm)
    assert not (tmp_path / "cert" / "labels.csv").exists()
