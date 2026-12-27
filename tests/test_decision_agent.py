"""Decision Agent + Response Agent, against the requirements:
  * only suspicious cases (open incidents) are analysed
  * the LLM proposes; Python validates (catalog, targets from the case, protected partners, proportion, wording)
  * the administrator approves or rejects; nothing runs before approval; only approved actions run
On a throw-away risk.db with a fake LLM: no API call, no pipeline results needed."""
from __future__ import annotations

import json

import pytest

from behavior_agent.risk import incidents, store as rstore
from decision_agent import agent, facts, store, validate as V
from response_agent import agent as resp


class FakeLLM:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def complete(self, msgs):
        self.calls += 1
        return json.dumps(self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]), "fake:llm"


def answer(**kw):
    a = {"priority": "P2", "confidence": "medium", "summary": "Files were copied to USB.", "rationale": ["copies to USB"],
         "innocent_explanation": "a backup", "what_would_change_it": ["a verdict"],
         "actions": [{"id": "review_case", "target": "U", "why": "a person decides"},
                     {"id": "preserve_evidence", "target": "U", "why": "keep a copy"},
                     {"id": "block_usb_storage", "target": "PC-U", "why": "copies to USB"}]}
    a.update(kw)
    return a


def _sustain(db):
    body = {"period_id": "PER-U-1", "days": 20, "stages": [{"stage": "exfiltration"}], "sources": ["file"], "evidence": []}
    db.execute("INSERT INTO ba_periods VALUES(?,?,?,?,?,?,?,?,?)", ("PER-U-1", "U", "2026-01-01", "2026-01-20", 1, 99, 99, json.dumps(body), "x"))
    db.commit()


@pytest.fixture
def db(tmp_path, monkeypatch):
    p = tmp_path / "risk.db"
    monkeypatch.setattr(rstore, "path", lambda dataset: p)
    monkeypatch.setattr(resp, "ROOT", tmp_path)
    monkeypatch.setattr(facts, "CONFIG", tmp_path / "decision_agent.json")
    (tmp_path / "decision_agent.json").write_text(json.dumps({"protected_domains": {"domains": ["partner.com"]}}))
    con = rstore.connect(p)
    for eid, what in (("e1", r"file_copy C:\Users\U\x.pdf → TO USB"), ("e2", "Send to b@partner.com;c@gmail.com [external]")):
        mod = "file" if eid == "e1" else "email"
        con.execute("INSERT INTO scored_events(module, event_id, user, ts, t, day, status, surprise, event_risk, alert, provisional, card_source, "
                    "top_feature, what, keys, rarity, reliability, contribution, version, processed, updated_wall) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (mod, eid, "U", "2026-01-10 21:00:00", 1768078800, "2026-01-10", "final", 5, 0.999, 1, 0, "personal", "x", what + " on PC-U",
                     "[]", 1e-4, 1.0, 1.0, "v", 1, "x"))
    iid = incidents.create(con, "U", "2026-01-10 21:00:00", {"condition": "C", "why": "linked"}, {"short": 1, "long": 1})
    incidents.attach(con, iid, con.execute("SELECT * FROM scored_events").fetchall(), "test")
    con.commit()
    yield con
    con.close()


def test_only_suspicious_cases_are_analysed(db):
    assert facts.open_case_users(db) == ["U"]
    assert facts.case_package(db, "NOBODY", __import__("behavior_agent.risk.policy", fromlist=["x"]).load("t"), "x") is None
    with pytest.raises(KeyError):
        agent.recommend("t", "NOBODY", reasoner=FakeLLM(answer()))


def test_package_targets_come_from_the_case_and_protect_partners(db):
    pk = facts.case_package(db, "U", __import__("behavior_agent.risk.policy", fromlist=["x"]).load("t"), "t")
    assert pk["allowed_targets"]["computer"] == ["PC-U"]
    assert pk["allowed_targets"]["domain"] == ["gmail.com"] and pk["approved_partner_domains"] == ["partner.com"]
    assert pk["data_left"]["by_channel"] == {"usb": 1, "external_mail": 1}


def test_validation_refuses_unsafe_or_ungrounded_answers(db):
    pk = facts.case_package(db, "U", __import__("behavior_agent.risk.policy", fromlist=["x"]).load("t"), "t")
    ok = answer()
    assert V.validate(ok, pk) == []
    bad = lambda **kw: " | ".join(V.validate(answer(**kw), pk))
    assert "unknown action" in bad(actions=[{"id": "review_case", "target": "U", "why": "x"}, {"id": "format_disk", "target": "PC-U", "why": "x"}])
    assert "not an allowed domain" in bad(actions=[{"id": "review_case", "target": "U", "why": "x"}, {"id": "block_domain", "target": "partner.com", "why": "x"}])
    assert "not an allowed computer" in bad(actions=[{"id": "review_case", "target": "U", "why": "x"}, {"id": "block_usb_storage", "target": "PC-BOSS", "why": "x"}])
    assert "not allowed for P3" in bad(priority="P3")                                   # containment for a P3
    assert "needs high confidence" in bad(priority="P1", actions=[{"id": "review_case", "target": "U", "why": "x"},
                                                                  {"id": "suspend_account", "target": "U", "why": "x"}])
    assert "include review_case" in bad(actions=[{"id": "preserve_evidence", "target": "U", "why": "x"}])
    assert "forbidden" in bad(summary="The employee is malicious.")
    assert "number 99" in bad(summary="99 files were copied.")
    assert "priority must be" in bad(priority="P0")


def test_llm_is_asked_again_and_titles_come_from_the_catalog(db):
    llm = FakeLLM(answer(priority="P9"), answer())
    r = agent.recommend("t", "U", reasoner=llm)
    assert llm.calls == 2 and r["status"] == "pending" and r["priority"] == "P2"
    assert {a["title"] for a in r["actions"]} >= {"Block USB storage on a computer"}
    assert agent.recommend("t", "U", reasoner=FakeLLM(answer()))["rec_id"] == r["rec_id"]     # same facts: no new analysis
    failed = agent.recommend("t", "U", force=True, reasoner=FakeLLM(answer(priority="P9")))
    assert failed["status"] == "failed" and store.get(db, r["rec_id"])["status"] == "superseded"


def test_nothing_runs_before_approval_and_only_approved_actions_run(db):
    r = agent.recommend("t", "U", reasoner=FakeLLM(answer()))
    assert db.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0                  # pending: nothing approved, nothing ran
    assert resp.execute_approved("t", r["rec_id"]) == []
    with pytest.raises(PermissionError):
        resp.execute(db, f"{r['rec_id']}-A1", "t")
    with pytest.raises(ValueError):
        agent.decide("t", r["rec_id"], True, "ana", action_ids=["suspend_account"])        # not in the recommendation
    out = agent.decide("t", r["rec_id"], True, "ana", "ok", ["review_case", "block_usb_storage"])
    st = {x["action"]: x["status"] for x in out["executed"]}
    assert st == {"review_case": "task", "block_usb_storage": "dry_run"}                     # preserve_evidence was not approved
    assert "USBSTOR" in out["executed"][1]["result"]["would_run"]
    rows = {a["action"]: a for a in store.actions_of(db, r["rec_id"])}
    assert set(rows) == {"review_case", "block_usb_storage"} and all(a["approved_by"] == "ana" for a in rows.values())
    with pytest.raises(PermissionError):
        resp.execute(db, f"{r['rec_id']}-A1", "t")                                         # an action runs once
    with pytest.raises(ValueError):
        agent.decide("t", r["rec_id"], False, "ana")                                       # already decided


def test_reject_runs_nothing_and_a_changed_case_cannot_be_approved(db):
    r = agent.recommend("t", "U", reasoner=FakeLLM(answer()))
    assert agent.decide("t", r["rec_id"], False, "ana", "normal backup")["executed"] == []
    assert db.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0
    r2 = agent.recommend("t", "U", force=True, reasoner=FakeLLM(answer()))
    incidents.create(db, "U", "2026-01-12 10:00:00", {"condition": "A", "why": "new"}, {"short": 1, "long": 1}); db.commit()
    with pytest.raises(ValueError, match="case changed"):
        agent.decide("t", r2["rec_id"], True, "ana")


def test_preserve_evidence_and_watchlist_are_real(db, tmp_path):
    r = agent.recommend("t", "U", reasoner=FakeLLM(answer(actions=[{"id": "review_case", "target": "U", "why": "x"},
                                                                   {"id": "preserve_evidence", "target": "U", "why": "x"},
                                                                   {"id": "increase_monitoring", "target": "U", "why": "x"}])))
    out = {x["action"]: x for x in agent.decide("t", r["rec_id"], True, "ana")["executed"]}
    assert out["preserve_evidence"]["status"] == "done" and (tmp_path / "data" / "evidence" / "t" / r["rec_id"] / "sha256.json").exists()
    assert out["increase_monitoring"]["status"] == "done" and "U" in resp.watchlist(db)


def test_only_suspicious_employees_are_analysed_automatically(db, monkeypatch):
    score = {"U": 40}
    monkeypatch.setattr(facts.engine, "snapshot", lambda con, u, pol, at=None: {"score": score.get(u, 0), "long": 0, "short": 0})
    assert facts.suspicious_users(db, {}) == [] and agent.pending("t") == []          # risk 40: not suspicious
    score["U"] = 85
    s = facts.suspicion(db, "U", {})
    assert s["status"] == "review" and agent.pending("t") == []                        # high risk, no lasting pattern: to review
    _sustain(db)
    assert facts.suspicious_users(db, {}) == ["U"] and agent.pending("t") == ["U"]    # risk AND Behavior Agent agree
    score["U"] = 80
    assert facts.suspicious_users(db, {}) == []                                       # "above 80" means more than 80


def test_a_recent_peak_counts_until_the_case_is_closed(db, monkeypatch):
    from datetime import datetime, timedelta
    _sustain(db)
    monkeypatch.setattr(facts.engine, "snapshot", lambda con, u, pol, at=None: {"score": 30, "long": 0, "short": 0})
    ago = lambda d: (datetime.now() - timedelta(days=d)).strftime("%Y-%m-%d %H:%M:%S")
    log = lambda at, sc: db.execute("INSERT INTO risk_log(user, at, wall, kind, score_after) VALUES('U', ?, 'x', 'new red event', ?)", (at, sc))
    log(ago(20), 99); db.commit()
    assert facts.suspicion(db, "U", {})["suspicious"] is False                         # peak older than 14 days
    log(ago(9), 95); db.commit()
    s = facts.suspicion(db, "U", {})
    assert s["suspicious"] and s["peak"] == 95 and s["now"] == 30                       # faded now, but peaked 9 days ago
    db.execute("UPDATE incidents SET status='resolved', resolved_at=?", (datetime.now().isoformat(timespec="seconds"),)); db.commit()
    assert facts.suspicion(db, "U", {})["suspicious"] is False                         # closed after the peak
    log(ago(0), 91); db.commit()
    assert facts.suspicion(db, "U", {})["suspicious"] is True                          # a NEW peak after the closure


def test_suspicious_without_incident_uses_recent_unusual_events(db, monkeypatch):
    db.execute("UPDATE incidents SET status='resolved'"); db.execute("UPDATE scored_events SET day=date('now')"); db.commit()
    _sustain(db)
    monkeypatch.setattr(facts.engine, "snapshot", lambda con, u, pol, at=None: {"score": 85, "long": 0, "short": 0})
    pk = facts.case_package(db, "U", {}, "t")
    assert pk["case"]["open_incidents"] == [] and pk["unusual_events_total"] == 2
    monkeypatch.setattr(facts.engine, "snapshot", lambda con, u, pol, at=None: {"score": 50, "long": 0, "short": 0})
    assert facts.case_package(db, "U", {}, "t") is None                                # not suspicious, no incident: nothing


def test_out_of_scope_automatic_recommendations_leave_the_queue(db):
    # U's risk in this test database is below 80: an automatic recommendation leaves the queue
    auto = agent.recommend("t", "U", reasoner=FakeLLM(answer()), origin="auto")
    assert agent.withdraw_out_of_scope("t") == [auto["rec_id"]] and store.get(db, auto["rec_id"])["status"] == "withdrawn"
    asked = agent.recommend("t", "U", force=True, reasoner=FakeLLM(answer()))             # the administrator asked: kept
    assert agent.withdraw_out_of_scope("t") == [] and store.get(db, asked["rec_id"])["status"] == "pending"
    with pytest.raises(ValueError):
        agent.decide("t", auto["rec_id"], True, "ana")                                     # a withdrawn one cannot be approved


def test_review_only_recommendation_needs_no_approval(db):
    r = agent.recommend("t", "U", reasoner=FakeLLM(answer(priority="P4", actions=[{"id": "review_case", "target": "U", "why": "x"}])))
    assert r["status"] == "info"
    with pytest.raises(ValueError):
        agent.decide("t", r["rec_id"], True, "ana")
    assert db.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0
