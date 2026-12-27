"""Cases (dashboard v2): trigger D (the Behavior Agent's suspicious period opens or confirms an incident), closing a case
with a verdict, and the write token of the dashboard. On a throw-away risk.db: no pipeline results needed."""
from __future__ import annotations

import pytest

from behavior_agent.behavior_score import link_periods
from behavior_agent.risk import engine as reng, incidents, policy, store

POL = policy.DEFAULTS


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "risk.db"
    con = store.connect(p)
    con.execute("INSERT INTO scored_events(module, event_id, user, ts, t, day, status, surprise, event_risk, alert, provisional, card_source, "
                "top_feature, what, keys, rarity, reliability, contribution, version, processed, updated_wall) "
                "VALUES('file','e1','U','2026-01-10 21:00:00',1768078800,'2026-01-10','final',5,0.999,1,0,'personal','to_usb',"
                "'report.docx -> TO USB','[]',0.0001,1.0,1.0,'v',1,'x')")
    con.commit()
    yield p, con
    con.close()


def period(open_=True):
    return {"period_id": "PER-U-2026-01-05", "user": "U", "open": open_, "days": 9, "start": "2026-01-05", "end": "2026-01-13",
            "first_ba_flag": "2026-01-10", "stages": [{"stage": "collection"}, {"stage": "exfiltration"}], "sources": ["file"],
            "evidence": [{"module": "file", "event_id": "e1"}]}


def test_period_without_incident_opens_a_sustained_incident(db):
    _, con = db
    out = link_periods(con, [period()], {"PER-U-2026-01-05"}, POL)
    assert len(out["sustained_opened"]) == 1
    inc = con.execute("SELECT * FROM incidents").fetchone()
    assert inc["trigger"] == "D" and inc["period_id"] == "PER-U-2026-01-05" and inc["needs_finding"] == 1
    assert "sustained behaviour: 9 days" in inc["reason"]
    assert con.execute("SELECT COUNT(*) FROM incident_evidence WHERE incident_id=?", (inc["id"],)).fetchone()[0] == 1
    # the next update finds it already tagged: nothing new
    again = link_periods(con, [period()], {"PER-U-2026-01-05"}, POL)
    assert again == {"sustained_opened": [], "sustained_tagged": []}


def test_period_tags_the_employees_open_incident_instead_of_a_second_one(db):
    _, con = db
    iid = incidents.create(con, "U", "2026-01-09 10:00:00", {"condition": "A", "why": "x"}, {"short": 1, "long": 1})
    out = link_periods(con, [period()], set(), POL)
    assert out == {"sustained_opened": [], "sustained_tagged": [iid]}
    assert con.execute("SELECT period_id FROM incidents WHERE id=?", (iid,)).fetchone()[0] == "PER-U-2026-01-05"


def test_closed_case_comes_back_only_when_the_period_changes(db):
    _, con = db
    link_periods(con, [period()], {"PER-U-2026-01-05"}, POL)
    iid = con.execute("SELECT id FROM incidents").fetchone()[0]
    incidents.resolve(con, iid, "checked", "benign", "ana")
    assert link_periods(con, [period()], set(), POL)["sustained_opened"] == []              # unchanged: stays closed
    assert len(link_periods(con, [period()], {"PER-U-2026-01-05"}, POL)["sustained_opened"]) == 1   # changed: new case
    assert link_periods(con, [period(open_=False)], {"PER-U-2026-01-05"}, POL)["sustained_opened"] == []


def test_close_case_closes_every_open_incident_with_the_verdict(db):
    path, con = db
    a = incidents.create(con, "U", "2026-01-09 10:00:00", {"condition": "A", "why": "x"}, {"short": 1, "long": 1})
    b = incidents.create(con, "U", "2026-01-11 10:00:00", {"condition": "C", "why": "y"}, {"short": 1, "long": 1})
    con.commit()
    eng = reng.Engine("test-no-policy", db=path)
    with pytest.raises(ValueError):
        eng.close_case("U", "maybe")
    out = eng.close_case("U", "false_positive", "normal project work", "ana")
    assert sorted(out["closed"]) == sorted([a, b])
    rows = con.execute("SELECT status, verdict, analyst, resolution FROM incidents").fetchall()
    assert all(tuple(r) == ("resolved", "false_positive", "ana", "normal project work") for r in rows)
    assert "False positive" in con.execute("SELECT reason FROM risk_log WHERE kind='incident closed' LIMIT 1").fetchone()[0]
    with pytest.raises(KeyError):
        eng.close_case("U", "watch")


def test_every_write_needs_the_dashboard_token(tmp_path):
    from fastapi.testclient import TestClient
    from behavior_agent.dashboard.app import create_app
    c = TestClient(create_app("no-such-dataset", token="secret", auth=False))
    for url in ("/api/case/U/close?verdict=watch", "/api/case/U/investigate", "/api/incident/X/resolve", "/api/run"):
        assert c.post(url).status_code == 403
        assert c.post(url, headers={"X-CYBERIA-Token": "wrong"}).status_code == 403
    html = c.get("/").text
    assert 'TOKEN = "secret"' in html and "{{" not in html and "/static/app.js" in html
    assert 'DEMO = "" === "1"' in html                      # the Lab is off without --demo
    assert 'DEMO = "1" === "1"' in TestClient(create_app("no-such-dataset", demo=True, token="t", auth=False)).get("/").text
