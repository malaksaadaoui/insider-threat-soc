"""The dynamic scenario agent (LLM generator) is its own synthetic employee, SYNTH01@PC-SYNTH01. No event it generates,
normal or malicious, is attributed to (or names) the monitored person USER@SARTHARION. The real collectors are not
touched; all employees (USER, SYNTH01, EMP001..EMP004) still end up in the one shared dataset.
No LLM is called: the planner gets a fixed plan written the way an LLM might (real profile folder, real mailbox)."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from data_agent.synthetic import agentic_agent, identity
from data_agent.synthetic.dynamic_planner import DynamicScenarioPlanner
from data_agent.synthetic.validator import ScenarioValidator
from behavior_agent.simulate.population import Population
from data_agent.export.to_cert_csv import SYNTH_PC, SYNTH_USER, default_labels_path, export
from data_agent.server.store import Store
from data_agent.common.config import Config
from data_agent.common.envelope import Event
from data_agent.common.spool import Spool

ROOT = Path(__file__).resolve().parents[1]
REAL_USER, REAL_PC = "USER", "SARTHARION"
RESERVED = ({REAL_USER}, {REAL_PC})


def llm_plan(kind: str) -> dict:
    """What an LLM may write: the real account in profile paths and mailboxes."""
    return {"scenario_type": kind, "objective": f"{kind} test scenario", "steps": [
        {"action": "logon", "offset_minutes": 0, "details": {}},
        {"action": "file_open", "offset_minutes": 2, "details": {"path": r"C:\Users\User\Documents\Q4_budget.xlsx"}},
        {"action": "http_visit", "offset_minutes": 5, "details": {"url": "https://drive.example.com/up", "domain": "drive.example.com"}},
        {"action": "email_receive", "offset_minutes": 8, "details": {"to": "user@company.com", "from_addr": "boss@company.com",
                                                                      "subject": "for USER: budget"}},
        {"action": "email_send", "offset_minutes": 12, "details": {"to": "rival@gmail.com; user@company.com",
                                                                   "from_addr": "user@company.com", "subject": "budget"}},
        {"action": "device_connect", "offset_minutes": 15, "details": {"drive": "E:"}},
        {"action": "file_copy", "offset_minutes": 17, "details": {"path": r"E:\Reports\report.xlsx", "drive": "E:", "to_removable": True}},
        {"action": "device_disconnect", "offset_minutes": 19, "details": {"drive": "E:"}},
        {"action": "file_write", "offset_minutes": 22, "details": {"path": r"C:\Users\USER\AppData\Local\Temp\x.log"}},
        {"action": "logoff", "offset_minutes": 30, "details": {}},
    ]}


def planner(plan: dict | None, reserved=RESERVED) -> DynamicScenarioPlanner:
    p = DynamicScenarioPlanner.__new__(DynamicScenarioPlanner)                 # no LLM client
    p.reserved_users, p.reserved_hosts = reserved
    p.validator = ScenarioValidator()
    if plan is None:
        p._call_llm = lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM must not be called"))
    else:
        p._call_llm = lambda *a, **k: {"content": json.dumps(plan)}
    return p


def generated(kind: str) -> list[Event]:
    ev = planner(llm_plan(kind)).generate_scenario(SYNTH_USER, SYNTH_PC, scenario_type=kind)
    assert ev, "scenario was rejected"
    return ev


def mentions_real(events) -> list[str]:
    return identity.identity_violations(events, *RESERVED)


# --- configuration ------------------------------------------------------------------------------------------------

def test_config_gives_the_dynamic_agent_a_separate_identity():
    cfg = Config.load(ROOT / "config" / "config.json")
    a = cfg.agentic_config
    assert (a["synthetic_user"], a["synthetic_pc"]) == ("SYNTH01", "PC-SYNTH01")
    assert (a["synthetic_user"], a["synthetic_pc"]) == (SYNTH_USER, SYNTH_PC)             # = export fallback identity
    users, hosts = identity.reserved_identities(cfg, a)
    identity.check_synthetic_identity(a["synthetic_user"], a["synthetic_pc"], users, hosts)  # not this PC / its account
    assert a["synthetic_user"] not in {"EMP001", "EMP002", "EMP003", "EMP004"}


def test_monitored_identity_is_refused():
    for user, pc in [(REAL_USER, "PC-SYNTH01"), ("SYNTH01", REAL_PC), ("user", "sartharion"), ("", "PC-SYNTH01")]:
        with pytest.raises(ValueError):
            identity.check_synthetic_identity(user, pc, *RESERVED)


def test_reserved_identities_come_from_this_machine(monkeypatch, tmp_path):
    monkeypatch.setattr(identity.getpass, "getuser", lambda: "User")
    (tmp_path / "map.json").write_text(json.dumps({"alice": "ALICE"}))
    cfg = SimpleNamespace(host="SARTHARION", user_map_path=str(tmp_path / "map.json"))
    users, hosts = identity.reserved_identities(cfg, {"reserved_users": ["bob"]})
    assert users == {"USER", "ALICE", "BOB"} and hosts == {"SARTHARION"}


def test_agent_does_not_start_with_the_real_identity(monkeypatch, tmp_path):
    monkeypatch.setattr(identity.getpass, "getuser", lambda: "User")
    monkeypatch.setattr(agentic_agent, "DynamicScenarioPlanner",
                        lambda **k: (_ for _ in ()).throw(AssertionError("planner must not be created")))
    cfg = SimpleNamespace(host="SARTHARION", user_map_path=None,
                          agentic_config={"enabled": True, "synthetic_user": "USER", "synthetic_pc": "SARTHARION"})
    errors = []
    metrics = SimpleNamespace(inc=lambda k, n=1: errors.append(k), touch=lambda k: None)
    sp = Spool(tmp_path / "spool.db")
    agentic_agent.run(cfg, sp, metrics, threading.Event())                    # returns instead of looping
    assert sp.size() == 0 and errors == ["agentic.errors"]
    sp.close()


# --- generated events -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["normal", "malicious"])
def test_every_generated_event_uses_the_synthetic_identity(kind):
    ev = generated(kind)
    assert {(e.user, e.host) for e in ev} == {(SYNTH_USER, SYNTH_PC)}
    assert {e.payload["_label"] for e in ev} == {kind}
    assert mentions_real(ev) == []
    files = [e.payload["path"] for e in ev if e.modality == "file"]
    assert r"C:\Users\SYNTH01\Documents\Q4_budget.xlsx" in files and r"C:\Users\SYNTH01\AppData\Local\Temp\x.log" in files
    mails = {e.activity: e.payload for e in ev if e.modality == "email"}
    assert mails["Email Send"]["from"] == "synth01@company.com"
    assert mails["Email Receive"]["to"] == "synth01@company.com"
    assert "user@" not in mails["Email Send"]["to"].lower()


def test_planner_refuses_to_generate_for_the_real_user():
    assert planner(None).generate_scenario(REAL_USER, REAL_PC) == []
    assert planner(None).generate_scenario(SYNTH_USER, REAL_PC) == []


def test_leak_check_catches_what_normalisation_would_miss():
    t = datetime(2026, 12, 4, 9, tzinfo=timezone.utc)
    bad = [Event(event_id="a" * 12, modality="logon", host=REAL_PC, user=SYNTH_USER, ts_utc=t, activity="Logon", source="x"),
           Event(event_id="b" * 12, modality="file", host=SYNTH_PC, user=SYNTH_USER, ts_utc=t, activity="File Write",
                 source="x", payload={"path": r"D:\Users\user\x.txt"}),
           Event(event_id="c" * 12, modality="email", host=SYNTH_PC, user=SYNTH_USER, ts_utc=t, activity="Email Send",
                 source="x", payload={"to": "a@x.com", "cc": ["USER@company.com"]})]
    assert len(mentions_real(bad)) == 3
    ok = Event(event_id="d" * 12, modality="email", host=SYNTH_PC, user=SYNTH_USER, ts_utc=t, activity="Email Send",
               source="x", payload={"to": "superuser@company.com", "path": r"C:\Users\Public\x.txt"})
    assert mentions_real([ok]) == []                                           # no false match on similar names


def test_rejected_scenario_publishes_nothing(monkeypatch):
    p = planner(llm_plan("malicious"))
    monkeypatch.setattr("data_agent.synthetic.dynamic_planner.normalise_plan", lambda plan, *a, **k: plan)   # pretend normalisation failed
    assert p.generate_scenario(SYNTH_USER, SYNTH_PC) == []


# --- one shared dataset with six employees -------------------------------------------------------------------------

def test_six_employees_in_one_dataset_and_real_user_has_only_real_events(tmp_path):
    t0 = datetime(2026, 11, 2, tzinfo=timezone.utc)
    pop = Population(start=t0.date().isoformat(), history_days=60, period_days=60).advance(t0 + timedelta(days=10))
    llm = generated("normal") + generated("malicious")
    ts = t0 + timedelta(days=3, hours=9)
    real = [Event(event_id=f"real{i:06d}", modality="file", host=REAL_PC, user=REAL_USER, ts_utc=ts + timedelta(minutes=i),
                  activity="File Write", source="watchdog", payload={"path": rf"C:\Users\User\Desktop\r{i}.txt"})
            for i in range(4)]
    st = Store(tmp_path / "raw.db"); st.insert_events(pop + llm + real); st.close()
    export(tmp_path / "raw.db", tmp_path / "cert", "UTC", dataset="unified")

    users = set()
    for m in ("logon", "file", "http", "email", "device"):
        df = pd.read_csv(tmp_path / "cert" / f"{m}.csv", dtype=str, keep_default_na=False)
        users |= set(df["user"])
        assert set(df.loc[df["user"] == SYNTH_USER, "pc"]) <= {SYNTH_PC}
        assert set(df.loc[df["user"] == REAL_USER, "pc"]) <= {REAL_PC}
    assert users == {REAL_USER, SYNTH_USER, "EMP001", "EMP002", "EMP003", "EMP004"}
    f = pd.read_csv(tmp_path / "cert" / "file.csv", dtype=str, keep_default_na=False)
    assert sorted(f.loc[f["user"] == REAL_USER, "id"]) == sorted(e.event_id for e in real)   # nothing synthetic for USER
    lab = pd.read_csv(default_labels_path(tmp_path / "cert"))
    assert REAL_USER not in set(lab["user"]) and set(lab["user"]) == {SYNTH_USER, "EMP001", "EMP002", "EMP003", "EMP004"}
    assert set(lab.loc[lab["user"] == SYNTH_USER, "label"]) == {"normal", "malicious"}


# --- scenario type chosen by Python, objective and scenario id stored ---------------------------------------------

def test_python_chooses_the_type_and_overrides_the_llm():
    p = planner(llm_plan("malicious"))                       # the LLM answers "malicious"...
    ev = p.generate_scenario(SYNTH_USER, SYNTH_PC, scenario_type="normal")
    assert ev and {e.payload["_label"] for e in ev} == {"normal"}   # ...but Python's choice wins


def test_malicious_ratio_controls_the_share():
    import random
    from data_agent.synthetic.dynamic_planner import DEFAULT_MALICIOUS_RATIO
    p = planner(None)
    p.malicious_ratio, p.rng = 0.2, random.Random(0)
    share = sum(p.choose_scenario_type() == "malicious" for _ in range(5000)) / 5000
    assert abs(share - 0.2) < 0.03
    p.malicious_ratio = 0.0
    assert {p.choose_scenario_type() for _ in range(200)} == {"normal"}
    assert DEFAULT_MALICIOUS_RATIO < 0.5
    with pytest.raises(ValueError):
        DynamicScenarioPlanner(malicious_ratio=1.5)


def test_every_event_stores_its_scenario_id_and_objective():
    a, b = generated("normal"), generated("malicious")
    for ev, kind in ((a, "normal"), (b, "malicious")):
        assert {e.payload["_objective"] for e in ev} == {f"{kind} test scenario"}
        assert len({e.payload["_scenario_id"] for e in ev}) == 1
    assert a[0].payload["_scenario_id"] != b[0].payload["_scenario_id"]
    assert a[0].payload["_scenario_id"].startswith(SYNTH_USER + "-")


def test_labels_file_carries_scenario_id_and_objective():
    from data_agent.export.to_cert_csv import synthetic_labels
    ev = generated("malicious")
    df = pd.DataFrame({"event_id": [e.event_id for e in ev], "modality": [e.modality for e in ev],
                       "user": [e.user for e in ev], "ts_utc": [e.ts_utc for e in ev],
                       "payload": [json.dumps(e.payload) for e in ev]})
    lab = synthetic_labels(df)
    assert set(lab["objective"]) == {"malicious test scenario"} and lab["scenario_id"].nunique() == 1
