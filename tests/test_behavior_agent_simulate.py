"""Corrected synthetic generator (behavior_agent/simulate): coherent, reproducible, one identity, labels kept apart from model input."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from behavior_agent.simulate.build import build
from behavior_agent.simulate.generator import SCENARIOS, Simulator

ATTACK_DAY = 30


def sim(seed=3, attack="S2_jobsearch_theft", profile="cert", days=75):
    return Simulator(seed, days=days, file_profile=profile, attack=attack, attack_day=ATTACK_DAY if attack else None).run()


def frame(events):
    return pd.DataFrame([{"event_id": e.event_id, "modality": e.modality, "user": e.user, "host": e.host, "ts": e.ts_utc,
                          "activity": e.activity, **{k: v for k, v in e.payload.items() if k in ("drive", "to_removable", "from_removable", "logon_type")}}
                         for e in events])


@pytest.mark.parametrize("attack", [None] + sorted(SCENARIOS))
def test_identity_order_and_sessions(attack):
    ev, truth, meta = sim(attack=attack)
    df = frame(ev)
    assert set(df["user"]) == {"USER"} and set(df["host"]) == {"SARTHARION"}
    assert df["ts"].is_monotonic_increasing                                   # timestamps sorted
    assert df["event_id"].is_unique and len(truth) == len(df)
    # authentication: never a Logoff without an open session; a Logon while open only as a Windows unlock (type 7)
    lg = df[df["modality"] == "logon"]
    open_ = False
    for r in lg.itertuples():
        if r.activity == "Logoff":
            assert open_, f"Logoff without open session at {r.ts}"
            open_ = False
        else:
            assert (not open_) or r.logon_type == 7, f"Logon while open that is not an unlock at {r.ts}"
            open_ = True
    assert not open_
    # every non-authentication event happens while a session is open
    state, bad = False, 0
    for r in df.itertuples():
        if r.modality == "logon":
            state = r.activity == "Logon"
        elif not state:
            bad += 1
    assert bad == 0
    # removable-media file events happen inside a device session on the same drive
    conn = None
    for r in df.itertuples():
        if r.modality == "device":
            conn = r.drive if r.activity == "Connect" else None
        elif r.modality == "file" and (r.to_removable or r.from_removable):
            assert conn == r.drive


def test_reproducible_with_seed():
    a, ta, _ = sim(seed=7); b, tb, _ = sim(seed=7); c, _, _ = sim(seed=8)
    assert [e.event_id for e in a] == [e.event_id for e in b] and ta.equals(tb)
    assert [e.event_id for e in a] != [e.event_id for e in c]


def test_realistic_daily_volume_and_no_bursts():
    ev, truth, _ = sim(attack=None)
    df = frame(ev); df["day"] = df["ts"].dt.date
    logons = df[(df["modality"] == "logon") & (df["activity"] == "Logon")].groupby("day").size()
    assert logons.max() <= 3                                                  # not ~75 logons a day
    work_days = df[df["modality"] == "logon"]["day"].nunique()
    assert 0.55 * 75 <= work_days <= 0.85 * 75                                # weekdays minus absences, a few weekends
    gaps = df[df["modality"] == "logon"]["ts"].diff().dt.total_seconds().dropna()
    assert gaps.min() >= 25 * 60                                              # no artificial logon/logoff bursts


def test_attack_is_injected_after_normal_history_and_labelled_by_action():
    ev, truth, meta = sim(attack="S2_jobsearch_theft")
    t = truth.assign(day=(pd.to_datetime(truth["ts_utc"]) - pd.Timestamp(meta["start"], tz="UTC")).dt.days)
    assert (t.loc[t["role"] != "normal", "day"] >= ATTACK_DAY).all()          # nothing before the attack start
    assert set(t["role"]) == {"normal", "attack_context", "malicious"}
    # normal background activity continues during the attack window
    assert ((t["day"] >= ATTACK_DAY) & (t["role"] == "normal")).sum() > 100
    # malicious = the harmful actions only; the device connects of the attack are context, not malicious
    mal = t[t["role"] == "malicious"]
    assert set(mal["modality"]) <= {"file", "http"}
    assert (t[(t["modality"] == "device") & (t["role"] != "normal")]["role"] == "attack_context").all()


@pytest.mark.parametrize("attack", sorted(SCENARIOS))
def test_every_scenario_produces_malicious_actions(attack):
    _, truth, meta = sim(attack=attack)
    assert (truth["role"] == "malicious").sum() >= 1, meta["attack_days"]


def test_labels_never_reach_model_input(tmp_path):
    meta = build(tmp_path / "run", seed=2, attack="S5_cloud_upload", attack_day=ATTACK_DAY, days=60)
    import sqlite3
    with sqlite3.connect(tmp_path / "run" / "raw_events.db") as c:
        payloads = [json.loads(p) for (p,) in c.execute("SELECT payload FROM raw_events")]
    assert payloads and not any(k in p for p in payloads for k in ("_label", "role", "_scenario"))
    for f in (tmp_path / "run" / "cert").glob("*.csv"):
        txt = f.read_text(encoding="utf-8").lower()
        assert "malicious" not in txt and "attack_context" not in txt, f.name
    assert not (tmp_path / "run" / "cert" / "labels.csv").exists()
    assert (tmp_path / "run" / "truth" / "events.csv").exists()
    assert meta["export_sizes"]["logon"] > 0


def test_file_profiles():
    ev, _, _ = sim(attack=None, profile="cert")
    paths = [e.payload["path"] for e in ev if e.modality == "file"]
    assert paths and all(p.count("\\") <= 2 for p in paths)                  # CERT shapes: R:\x.ext or X:\DIR\x.ext
    assert {p.rsplit(".", 1)[-1] for p in paths} <= {"doc", "pdf", "zip", "jpg", "txt", "exe"}
    ev, _, _ = sim(attack=None, profile="windows")
    paths = [e.payload["path"] for e in ev if e.modality == "file"]
    assert paths and all(p.count("\\") >= 3 for p in paths)                  # nested live-like paths (OTHER for the CERT vocabulary)


def test_invalid_schedule_is_rejected():
    with pytest.raises(ValueError):
        Simulator(1, days=40, attack="S2_jobsearch_theft", attack_day=30).run()
