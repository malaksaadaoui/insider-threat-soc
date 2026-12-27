"""Live LLM scenario generator: scenarios are sequential (no overlap / interleaving) and incoherent sessions are rejected.
No LLM is called: the overlap guard runs before the plan request."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from data_agent.synthetic import agentic_agent
from data_agent.synthetic.dynamic_planner import DynamicScenarioPlanner
from data_agent.synthetic.validator import ScenarioValidator
from data_agent.common.envelope import Event


def ev(i, act, minutes, t0):
    return Event(event_id=f"evt{i:08d}", modality="logon", host="SARTHARION", user="USER", ts_utc=t0 + timedelta(minutes=minutes),
                 activity=act, source="llm_agent:test")


def test_wait_until_window_clears_previous_scenario():
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    assert agentic_agent.wait_seconds(now, None) == 0
    assert agentic_agent.wait_seconds(now, now - timedelta(minutes=10)) == 50 * 60 + 1
    assert agentic_agent.wait_seconds(now, now - timedelta(minutes=61)) == 0


def test_planner_refuses_overlapping_window_before_calling_llm():
    p = DynamicScenarioPlanner.__new__(DynamicScenarioPlanner)               # no LLM client needed
    p._create_plan = lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM must not be called"))
    now = datetime.now(timezone.utc)
    assert p.generate_scenario("USER", "SARTHARION", not_before=now - timedelta(minutes=5)) == []


def test_state_roundtrip(tmp_path):
    t = datetime(2026, 12, 3, 11, 30, tzinfo=timezone.utc)
    agentic_agent.save_last_end(t, tmp_path / "s.json")
    assert agentic_agent.load_last_end(tmp_path / "s.json") == t
    assert agentic_agent.load_last_end(tmp_path / "missing.json") is None


def test_validator_rejects_orphan_logoff_and_open_session():
    t0 = datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc)
    v = ScenarioValidator()
    ok, errs = v.validate([ev(1, "Logoff", 0, t0), ev(2, "Logon", 5, t0), ev(3, "Logoff", 9, t0)])
    assert not ok and any("Logoff without Logon" in e for e in errs)
    ok, errs = v.validate([ev(4, "Logon", 0, t0)])
    assert not ok and any("Session not closed" in e for e in errs)
    ok, errs = v.validate([ev(5, "Logon", 0, t0), ev(6, "Logoff", 30, t0)])
    assert ok and not errs
