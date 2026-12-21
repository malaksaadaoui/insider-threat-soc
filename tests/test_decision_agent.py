"""Risk & Decision Agent (decision_agent/), steps 1-5 and 7: business inputs, context, hypothesis, calibration, risk,
action, and the event-driven agent end to end on a temporary risk.db / decision.db."""
import json
from datetime import datetime

import pytest
import yaml

from cyberia.risk import store as rstore
from decision_agent import action, agent, calibration, config, context, hypothesis, risk, store

NUMS = {"data_sensitivity_impact": {"public": 5, "internal": 40, "confidential": 150, "restricted": 400},
        "privilege_multiplier": {"standard": 1, "elevated": 1.5, "admin": 2.5},
        "actions": {"monitor": {"cost": 0, "disruption_if_benign": 0, "residual_risk": 1.0, "analyst_minutes": 0},
                    "ticket": {"cost": 0.5, "disruption_if_benign": 0, "residual_risk": 0.8, "analyst_minutes": 20},
                    "notify_analyst": {"cost": 1.5, "disruption_if_benign": 0.5, "residual_risk": 0.45, "analyst_minutes": 45},
                    "reversible_containment": {"cost": 2, "disruption_if_benign": 6, "residual_risk": 0.15, "analyst_minutes": 30},
                    "strong_containment": {"cost": 4, "disruption_if_benign": 30, "residual_risk": 0.03, "analyst_minutes": 60,
                                           "requires_approval": False}},     # the code must still require approval
        "soc_capacity": {"analyst_minutes_per_day": 240}}


def to_fill(d):
    return {k: to_fill(v) if isinstance(v, dict) else ("to fill" if k != "requires_approval" else v) for k, v in d.items()}


def write(p, d):
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    return p


def cfg_complete(tmp_path):
    return config.load(write(tmp_path / "d.yaml", NUMS), tmp_path / "none.yaml")


# ------------------------------------------------------------------------------------------------ config
def test_shipped_config_has_no_number_only_to_fill():
    c = config.load(config.CONFIG, tmp_path_none := config.ROOT / "does-not-exist.yaml")
    assert c["to_fill"] == [".".join(p) for p in config.required_paths()]      # every business input is still "to fill"
    assert c["status"] == "business inputs missing" and not tmp_path_none.exists()


def test_config_status_complete_demo_missing(tmp_path):
    c = cfg_complete(tmp_path)
    assert c["status"] == "complete" and c["to_fill"] == []
    assert c["values"]["actions"]["strong_containment"]["requires_approval"] is True
    blank = write(tmp_path / "blank.yaml", {"demo_placeholders_allowed": False, **to_fill(NUMS)})
    m = config.load(blank, write(tmp_path / "demo.yaml", NUMS))
    assert m["status"] == "business inputs missing" and m["values"]["soc_capacity"]["analyst_minutes_per_day"] is None
    demo = write(tmp_path / "blank2.yaml", {"demo_placeholders_allowed": True, **to_fill(NUMS)})
    d = config.load(demo, tmp_path / "demo.yaml")
    assert d["status"] == "demo placeholders" and d["values"]["data_sensitivity_impact"]["restricted"] == 400
    assert d["missing"] == []


def test_config_rejects_a_non_number(tmp_path):
    bad = json.loads(json.dumps(NUMS)); bad["soc_capacity"]["analyst_minutes_per_day"] = "a lot"
    with pytest.raises(ValueError):
        config.load(write(tmp_path / "bad.yaml", bad), tmp_path / "none.yaml")


# ------------------------------------------------------------------------------------------------ context
def test_context_unknown_is_never_safe(tmp_path):
    emp = write(tmp_path / "emp.yaml", {"employees": {"ann": {"role": "accountant", "privilege": "standard", "data_sensitivity": "internal"}}})
    ph = tmp_path / "phish.csv"
    ph.write_text("user,result,tested_at\nANN,passed,2026-01-01\nANN,failed,2026-03-01\nBOB,maybe,2026-01-01\n", encoding="utf-8")
    kw = {"employees_path": emp, "phish_path": ph, "pipeline_dir": tmp_path}
    ann = context.build("Ann", **kw)
    assert ann["privilege"] == "standard" and ann["phish360"]["result"] == "failed"           # the latest test wins
    assert context.impact_levels(ann) == ("internal", "standard", [])
    bob = context.build("bob", **kw)
    assert bob["role"] == bob["privilege"] == bob["data_sensitivity"] == bob["phish360"]["result"] == "unknown"
    s, p, notes = context.impact_levels(bob)
    assert (s, p) == ("restricted", "admin") and len(notes) == 2                              # highest level, said out loud
    demo = context.build("bob", demo_employees={"BOB": {"privilege": "elevated"}}, **kw)
    assert demo["privilege"] == "elevated" and demo["source"].startswith("demo placeholder")


# ------------------------------------------------------------------------------------------------ hypothesis
def report(stages=("access", "preparation", "collection", "exfiltration"), pc="PC-1", n=3, **kw):
    r = {"period_id": "PER-X-2026-01-01", "user": "X", "days": 10, "evidence_count": n,
         "stages": [{"stage": s, "first_seen": f"2026-01-0{i + 1} 10:00", "evidence": 2, "what": s} for i, s in enumerate(stages)],
         "evidence": [{"stage": "access", "what": f"Logon on {pc}"}], "ba_stat_peak": 10.0, "model_peak_weight": 3.0,
         "stages_in_order": len(stages), "last_evidence_at": "2026-01-10 10:00:00"}
    return r | kw


def ctx(**kw):
    return {"phish360": {"result": "unknown"}, "usual_computers": ["PC-1"], "past_verdicts": []} | kw


def test_hypothesis_order():
    assert hypothesis.decide(report(), ctx(), None)["label"] == "insufficient_data"
    assert hypothesis.decide(report(n=0), ctx(), 0.5)["label"] == "insufficient_data"
    assert hypothesis.decide(report(), ctx(phish360={"result": "failed", "tested_at": "x"}), 0.5)["label"] == "phishing_victim"
    assert hypothesis.decide(report(pc="PC-9"), ctx(), 0.5)["label"] == "compromised_account"
    ins = hypothesis.decide(report(), ctx(), 0.5)
    assert ins["label"] == "insider" and "data left the company: 2 red events" in ins["because"][0]
    assert "after preparation and collection" in ins["because"][1]
    legit = hypothesis.decide(report(stages=("access", "collection")), ctx(past_verdicts=[
        {"verdict": "benign", "stages": ["access", "collection"], "case_id": "CASE-OLD"}]), 0.5)
    assert legit["label"] == "legitimate_change" and "CASE-OLD" in legit["because"][-1]
    # no usual computer known: an unknown PC is not evidence of a compromised account
    assert hypothesis.decide(report(pc="PC-9"), ctx(usual_computers=[]), 0.5)["label"] == "insider"


# ------------------------------------------------------------------------------------------------ calibration
def rows(pairs, source="simulation"):
    return [{"period_id": f"P{i}", "label": y, "x": x, "source": source} for i, (x, y) in enumerate(pairs)]


def test_calibration_needs_both_outcomes_and_leaves_the_case_out():
    one = rows([([1, 1], 1), ([2, 2], 1)])
    assert calibration.probability(one, {"period_id": "new"})["p"] is None
    two = rows([([1, 1], 0), ([9, 9], 1)])
    # the case itself is left out: with only one other label, one class -> unknown
    assert calibration.probability(two, {"period_id": "P1", "ba_stat_peak": 9, "model_peak_weight": 9})["p"] is None


def test_calibration_is_monotone_and_analyst_wins():
    data = rows([([1, 1], 0), ([2, 1], 0), ([2, 2], 0), ([8, 7], 1), ([9, 8], 1), ([7, 9], 1)])
    lo = calibration.probability(data, {"period_id": "new", "ba_stat_peak": 1, "model_peak_weight": 1})
    hi = calibration.probability(data, {"period_id": "new", "ba_stat_peak": 9, "model_peak_weight": 9})
    assert lo["status"] == "calibrated" and 0 < lo["p"] < 0.5 < hi["p"] < 1
    flipped = data + [{"period_id": f"P{i}", "label": 1 - r["label"], "x": r["x"], "source": "analyst"} for i, r in enumerate(data)]
    hi2 = calibration.probability(flipped, {"period_id": "new", "ba_stat_peak": 9, "model_peak_weight": 9})
    assert hi2["p"] < 0.5 and hi2["sources"] == ["analyst"]                 # one label per period, the analyst's


# ------------------------------------------------------------------------------------------------ risk + action
def test_risk_formula(tmp_path):
    c = cfg_complete(tmp_path)
    r = report(last_evidence_at="2026-01-10 10:00:00")
    unknown_ctx = {"data_sensitivity": "unknown", "privilege": "unknown"}
    rk = risk.compute(r, unknown_ctx, {"p": 0.5, "status": "calibrated"}, c, datetime(2026, 1, 10, 10), short_half_life_hours=6)
    assert rk["impact"] == 400 * 2.5                                        # unknown -> restricted x admin
    assert rk["urgency"] == pytest.approx(0.5 * 1000 * 1.0 * 1.0)          # just now, 4/4 stages
    assert rk["risk"] == pytest.approx(0.5 * 1000 + rk["urgency"])
    later = risk.compute(r, unknown_ctx, {"p": 0.5}, c, datetime(2026, 1, 10, 16), short_half_life_hours=6)
    assert later["urgency"] == pytest.approx(rk["urgency"] / 2)            # one half-life later
    none = risk.compute(r, unknown_ctx, {"p": None}, c, datetime(2026, 1, 10, 10), short_half_life_hours=6)
    assert none["risk"] is None and none["urgency"] is None


def test_action_lowest_expected_cost_capacity_and_approval(tmp_path):
    c = cfg_complete(tmp_path)
    acts = c["values"]["actions"]
    ec = action.expected_costs(0.9, 1000, acts)
    assert ec["strong_containment"] == pytest.approx(4 + 0.1 * 30 + 0.03 * 1000)
    big = action.choose({"probability": 0.9, "risk": 1000}, c, 240)
    assert big["chosen"] == min(ec, key=ec.get) == "strong_containment" and big["status"] == "pending_approval"
    small = action.choose({"probability": 0.05, "risk": 1}, c, 240)
    assert small["chosen"] == "monitor" and small["status"] == "proposed"
    full = action.choose({"probability": 0.9, "risk": 1000}, c, 35)          # strong (60 min) and notify (45) do not fit
    assert full["capacity_limited"] and full["preferred_with_free_capacity"] == "strong_containment"
    assert full["chosen"] == "reversible_containment"                        # the cheapest that fits (30 min)


def test_unknown_goes_to_a_human_never_monitor(tmp_path):
    c = cfg_complete(tmp_path)
    a = action.choose({"probability": None, "risk": None}, c, 240)
    assert a["chosen"] == "notify_analyst" and a["expected_costs"] is None
    assert action.choose({"probability": None, "risk": None}, c, 30)["chosen"] == "ticket"
    missing = config.load(write(tmp_path / "m.yaml", {"demo_placeholders_allowed": False, **to_fill(NUMS)}), tmp_path / "none.yaml")
    assert action.choose({"probability": 0.9, "risk": 10}, missing, None)["chosen"] == "notify_analyst"


# ------------------------------------------------------------------------------------------------ agent end to end
def ba_report(period_id, user, rev=1, written="2026-01-10T00:00:00", stages=("access", "preparation", "collection", "exfiltration"), **kw):
    p = report(stages=stages, pc=f"PC-{user}") | {"period_id": period_id, "user": user, "start": "2026-01-01", "end": "2026-01-10",
                                                  "open": True, "ba_score_now": 99.0, "ba_score_peak": 99.0, "model_score_peak": 90.0,
                                                  "drift_now": 3.0, "sources": ["file"], "incidents": []} | kw
    return {"report_id": f"BAR-{period_id[4:]}-{rev}", "written": written, **p}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(rstore, "path", lambda ds: tmp_path / "risk.db")
    monkeypatch.setattr(store, "path", lambda ds: tmp_path / "decision.db")
    monkeypatch.setattr(store, "outbox", lambda ds: tmp_path / "outbox")
    con = rstore.connect(tmp_path / "risk.db")
    con.close()
    emp = write(tmp_path / "emp.yaml", {"employees": {"A": {"role": "dev", "privilege": "standard", "data_sensitivity": "internal"}}})
    kw = {"employees_path": emp, "phish_path": tmp_path / "none.csv", "pipeline_dir": tmp_path}
    return tmp_path, cfg_complete(tmp_path), kw


def put(tmp_path, *reports, periods=None):
    con = rstore.connect(tmp_path / "risk.db")
    for r in reports:
        con.execute("INSERT INTO ba_reports(report_id, period_id, user, written, hash, body) VALUES(?,?,?,?,?,?)",
                    (r["report_id"], r["period_id"], r["user"], r["written"], "h", json.dumps(r)))
    for pid in periods if periods is not None else {r["period_id"] for r in reports}:
        u = pid.split("-")[1]
        con.execute("INSERT OR REPLACE INTO ba_periods VALUES(?,?,?,?,?,?,?,?,?)", (pid, u, "2026-01-01", "2026-01-10", 1, 99, 99, "{}", "w"))
    con.commit(); con.close()


def label(tmp_path, *items):
    con = store.connect(tmp_path / "decision.db")
    for pid, y, x in items:
        con.execute("INSERT INTO labelled(period_id, user, label, x, source, note, wall) VALUES(?,?,?,?,?,?,?)",
                    (pid, "Z", y, json.dumps(x), "simulation", "", "w"))
    con.commit(); con.close()


NOW = datetime(2026, 1, 10, 12)


def test_agent_one_case_per_period_unknown_probability_goes_to_a_human(env):
    tmp, c, kw = env
    put(tmp, ba_report("PER-A-2026-01-01", "A"), ba_report("PER-B-2026-01-01", "B"))
    out = agent.process_pending("t", now=NOW, cfg=c, ctx_kw=kw)
    assert out["reports"] == 2 and {d["case"] for d in out["decisions"]} == {"CASE-A-2026-01-01", "CASE-B-2026-01-01"}
    assert all(d["hypothesis"] == "insufficient_data" and d["action"] == "notify_analyst" for d in out["decisions"])
    assert agent.process_pending("t", now=NOW, cfg=c, ctx_kw=kw)["reports"] == 0           # each report is handled once
    body = json.loads((tmp / "outbox" / "CASE-A-2026-01-01-r1.json").read_text(encoding="utf-8"))
    assert body["schema"] == agent.SCHEMA and body["explanation"] is None and body["config_status"] == "complete"
    assert body["context"]["privilege"] == "standard"
    con = store.connect(tmp / "decision.db")
    try:
        assert store.verify_audit(con)["ok"]
        steps = [r[0] for r in con.execute("SELECT step FROM audit_log WHERE case_id='CASE-A-2026-01-01'")]
        assert steps == ["1 intake", "2 context", "3 hypothesis", "4 risk", "5 action", "7 output"]
        con.execute("UPDATE audit_log SET detail='{}' WHERE id=2"); con.commit()
        assert store.verify_audit(con) == {"ok": False, "broken_at": 2}                    # tampering is visible
    finally:
        con.close()


def test_agent_revision_calibrated_capacity_and_stale_reports(env):
    tmp, c, kw = env
    label(tmp, ("PER-Z-1", 0, [1.0, 1.0]), ("PER-Z-2", 0, [2.0, 1.0]), ("PER-Z-3", 1, [12.0, 4.0]), ("PER-Z-4", 1, [11.0, 3.0]))
    put(tmp, ba_report("PER-A-2026-01-01", "A"))
    put(tmp, ba_report("PER-GONE-2026-01-01", "GONE"), periods=[])         # its period no longer exists: not a case
    d1 = agent.process_pending("t", now=NOW, cfg=c, ctx_kw=kw)["decisions"]
    assert [d["case"] for d in d1] == ["CASE-A-2026-01-01"]
    assert d1[0]["hypothesis"] == "insider" and d1[0]["p"] > 0.5
    put(tmp, ba_report("PER-A-2026-01-01", "A", rev=2, written="2026-01-11T00:00:00", ba_score_now=100.0), periods=[])
    d2 = agent.process_pending("t", now=NOW, cfg=c, ctx_kw=kw)["decisions"]
    assert [(d["case"], d["revision"]) for d in d2] == [("CASE-A-2026-01-01", 2)]       # same case, new revision
    con = store.connect(tmp / "decision.db")
    try:
        assert con.execute("SELECT COUNT(*) FROM cases").fetchone()[0] == 1
        # the second revision does not count the case's own first revision against today's capacity
        assert agent._minutes_used_today(con, NOW.strftime("%Y-%m-%d"), "CASE-A-2026-01-01") == 0
    finally:
        con.close()
    fb = agent.record_feedback("t", "CASE-A-2026-01-01", "benign", "analyst-1", "known project")
    assert fb["verdict"] == "benign"
    con = store.connect(tmp / "decision.db")
    try:
        lab = con.execute("SELECT label, source FROM labelled WHERE period_id='PER-A-2026-01-01'").fetchone()
        assert (lab["label"], lab["source"]) == (0, "analyst") and store.verify_audit(con)["ok"]
    finally:
        con.close()
    with pytest.raises(ValueError):
        agent.record_feedback("t", "CASE-A-2026-01-01", "maybe")


def test_strong_containment_always_waits_for_approval(env):
    tmp, c, kw = env
    label(tmp, ("PER-Z-1", 0, [1.0, 1.0]), ("PER-Z-2", 0, [2.0, 1.0]), ("PER-Z-3", 1, [12.0, 4.0]), ("PER-Z-4", 1, [11.0, 3.0]))
    put(tmp, ba_report("PER-ADM-2026-01-01", "ADM", ba_stat_peak=20.0, model_peak_weight=6.0, last_evidence_at="2026-01-10 11:00:00"))
    d = agent.process_pending("t", now=NOW, cfg=c, ctx_kw=kw)["decisions"][0]           # unknown employee: highest impact
    assert d["action"] == "strong_containment" and d["status"] == "pending_approval"


def test_redeciding_a_batch_does_not_count_the_old_revisions_against_capacity(env):
    tmp, c, kw = env
    c["values"]["soc_capacity"]["analyst_minutes_per_day"] = 60.0
    put(tmp, ba_report("PER-A-2026-01-01", "A"), ba_report("PER-B-2026-01-01", "B"))
    first = agent.process_pending("t", now=NOW, cfg=c, ctx_kw=kw)["decisions"]       # p unknown: both go to a human
    assert sorted(d["action"] for d in first) == ["notify_analyst", "ticket"]          # 45 + 20 > 60: the second is a ticket
    label(tmp, ("PER-Z-1", 0, [1.0, 1.0]), ("PER-Z-2", 0, [2.0, 1.0]), ("PER-Z-3", 1, [12.0, 4.0]), ("PER-Z-4", 1, [11.0, 3.0]))
    con = store.connect(tmp / "decision.db")
    con.execute("DELETE FROM consumed_reports"); con.commit(); con.close()            # what --rebuild does
    agent.process_pending("t", now=NOW, cfg=c, ctx_kw=kw)
    con = store.connect(tmp / "decision.db")
    try:
        bodies = [json.loads(r[0]) for r in con.execute("SELECT body FROM decisions WHERE revision=2 ORDER BY decided_wall, rowid")]
    finally:
        con.close()
    assert bodies[0]["action"]["minutes_free_before"] == 60.0                         # the first re-decided case sees it all
    used = bodies[0]["action"]["analyst_minutes"] or 0
    assert bodies[1]["action"]["minutes_free_before"] == 60.0 - used                  # only the NEW decision holds minutes
