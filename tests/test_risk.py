"""Risk engine (behavior_agent/risk/): evidence, links, no double counting, two clocks, triggers, incidents, audit, replay."""
import copy
import sqlite3

import pandas as pd

from behavior_agent.risk import calibrate, engine, links, policy, store, trigger

POL = copy.deepcopy(policy.DEFAULTS)
POL["trigger"].update({"accumulated": 6.0, "pattern_short": 2.0, "critical": 1e9})


def row(user, eid, ts, module="file", alert=1, risk=0.9999, top="x", what="file_copy C:\\a\\report.xlsx → TO USB", card="personal", prov=False):
    return {"module": module, "event_id": eid, "user": user, "timestamp": ts, "day": ts[:10], "surprise": 5.0, "event_risk": risk,
            "alert": alert, "top_feature": top, "card_source": card, "provisional": prov, "what": what}


def eng(tmp_path, name="r.db"):
    return engine.Engine("t", db=tmp_path / name, pol=copy.deepcopy(POL), now=pd.Timestamp("2026-12-08 23:00").to_pydatetime())


def test_contribution_and_reliability():
    assert calibrate.contribution(0, 0.99999, POL) == 0
    assert calibrate.contribution(1, 0.999, POL) == 1.0              # 1 in 1000 -> 1
    assert abs(calibrate.contribution(1, 0.99999, POL) - 3.0) < 1e-6  # 1 in 100 000 -> 3
    assert calibrate.reliability("personal", False, POL) == 1.0
    assert calibrate.reliability("start scale", False, POL) == 0.5
    assert calibrate.reliability("personal", True, POL) == 0.3


def test_link_keys():
    assert {"usb", "file:c:\\a\\report.xlsx", "filename:report.xlsx"} <= set(links.keys("file", "file_copy C:\\a\\report.xlsx → TO USB"))
    assert links.keys("email", "Send to bob@rival.com;ann@company.com [external]") == ["maildomain:rival.com"]
    assert links.keys("http", "3 web request(s) in this hour: 127.0.0.1:8050, intranet.company.com, dropbox.com") == ["web:dropbox.com"]
    assert links.keys("device", "USB Connect on PC-1") == ["usb"]


def items(*specs):
    out = []
    for i, (m, t_h, keys, sig) in enumerate(specs):
        out.append({"module": m, "event_id": str(i), "t": t_h * 3600.0, "day": "2026-12-01", "c": 1.0, "rel": 1.0, "keys": keys, "sig": (m, sig)})
    trigger.damping(out, POL)
    return out


def test_linked_events_count_once_and_sources_add_with_falling_weight():
    same = items(("file", 0, ["filename:a.xlsx"], "s1"), ("file", 30, ["filename:a.xlsx"], "s2"))        # 30 h apart, same file
    a = trigger.assess(same, 30 * 3600.0, POL)
    assert len(a["clusters"]) == 1 and a["long"] < 1.0 + 1e-9          # one piece of evidence: the max, not the sum
    two = items(("device", 0, ["usb"], "s1"), ("file", 0.5, ["usb"], "s2"))
    a = trigger.assess(two, 0.5 * 3600.0, POL)
    assert len(a["clusters"]) == 1 and 1.4 < a["long"] < 1.5           # 1 + 1/2 (two sources)
    apart = items(("device", 0, [], "s1"), ("email", 100, [], "s2"))
    assert len(trigger.assess(apart, 100 * 3600.0, POL)["clusters"]) == 2


def test_repeats_count_less_and_risk_fades_on_two_clocks():
    rep = items(*[("http", h * 24, [], "same") for h in range(5)])
    assert [round(x["w"], 2) for x in rep][0] == 1.0 and rep[-1]["w"] < 0.4
    one = items(("email", 0, [], "s"))
    a0 = trigger.assess(one, 0.0, POL)
    hl_s, hl_l = trigger.half_lives(POL)
    a1 = trigger.assess(one, hl_l, POL)
    assert abs(a1["long"] - a0["long"] / 2) < 1e-3                       # halved after one slow half-life
    assert trigger.assess(one, hl_s, POL)["short"] < a0["short"] / 1.9   # the fast clock halves in hours


def test_engine_is_idempotent_and_changed_scores_replace(tmp_path):
    e = eng(tmp_path)
    rows = pd.DataFrame([row("A", "1", "2026-12-08 10:00:00"), row("A", "2", "2026-12-08 10:05:00", alert=0)])
    r1 = e.process(rows, "live")
    assert r1["new"] == 2 and r1["assessed"] == 1
    r2 = e.process(rows, "live")
    assert r2["new"] == 0 and r2["changed"] == 0 and r2["assessed"] == 0
    con = sqlite3.connect(tmp_path / "r.db")
    n_log = con.execute("SELECT COUNT(*) FROM risk_log").fetchone()[0]
    rows2 = pd.DataFrame([row("A", "1", "2026-12-08 10:00:00", risk=0.99999)])   # same event, new score
    e.process(rows2, "live")
    assert con.execute("SELECT COUNT(*) FROM scored_events").fetchone()[0] == 2
    assert con.execute("SELECT COUNT(*) FROM risk_log").fetchone()[0] == n_log + 1
    assert con.execute("SELECT contribution FROM scored_events WHERE event_id='1'").fetchone()[0] == 3.0


def test_employees_are_never_mixed(tmp_path):
    e = eng(tmp_path)
    e.process(pd.DataFrame([row("A", "1", "2026-12-08 10:00:00"), row("B", "2", "2026-12-08 10:01:00", alert=0)]), "live")
    con = store.connect(tmp_path / "r.db")
    a = engine.snapshot(con, "A", POL, pd.Timestamp("2026-12-08 10:02").to_pydatetime())
    b = engine.snapshot(con, "B", POL, pd.Timestamp("2026-12-08 10:02").to_pydatetime())
    assert a["long"] > 0 and b["long"] == 0


def burst(user):      # USB + copies of the same file + external mail: linked, several sources
    return pd.DataFrame([row(user, user + "d1", "2026-12-08 10:00:00", module="device", what="USB Connect on PC-1", risk=0.99999),
                         row(user, user + "f1", "2026-12-08 10:02:00", risk=0.99999),
                         row(user, user + "f2", "2026-12-08 10:03:00", what="file_copy C:\\a\\plan.docx → TO USB", risk=0.9999, top="y")])


def test_pattern_opens_one_incident_then_linked_evidence_is_added(tmp_path):
    e = eng(tmp_path)
    r = e.process(burst("A"), "live")
    assert len(r["incidents_opened"]) == 1
    iid = r["incidents_opened"][0]
    r2 = e.process(pd.DataFrame([row("A", "f3", "2026-12-08 15:00:00", what="file_copy D:\\x\\report.xlsx → TO USB", top="z")]), "live")
    assert r2["incidents_opened"] == []
    con = sqlite3.connect(tmp_path / "r.db")
    assert con.execute("SELECT COUNT(*) FROM incident_evidence WHERE incident_id=?", (iid,)).fetchone()[0] == 4
    assert con.execute("SELECT state_after FROM risk_log ORDER BY id DESC LIMIT 1").fetchone()[0] == "INVESTIGATING"


def test_decay_and_closing_never_delete_evidence(tmp_path):
    e = eng(tmp_path)
    iid = e.process(burst("A"), "live")["incidents_opened"][0]
    e.now = pd.Timestamp("2027-03-01").to_pydatetime()              # months later: risk ~0, evidence still there
    con = store.connect(tmp_path / "r.db")
    assert engine.snapshot(con, "A", POL, e.now)["long"] < 0.01
    assert con.execute("SELECT COUNT(*) FROM incident_evidence WHERE incident_id=?", (iid,)).fetchone()[0] == 3
    e.resolve(iid, "checked: project work")
    assert con.execute("SELECT status FROM incidents WHERE id=?", (iid,)).fetchone()[0] == "resolved"
    assert con.execute("SELECT COUNT(*) FROM incident_evidence WHERE incident_id=?", (iid,)).fetchone()[0] == 3
    e.process(burst("A").assign(event_id=lambda d: d["event_id"] + "b", timestamp=lambda d: d["timestamp"].str.replace("2026-12-08", "2027-03-01"),
                                day="2027-03-01"), "live")
    assert con.execute("SELECT COUNT(*) FROM incidents WHERE user='A'").fetchone()[0] == 2     # new activity -> new incident


def test_replay_is_deterministic(tmp_path):
    rows = pd.concat([burst("A"), burst("B").assign(timestamp=lambda d: d["timestamp"].str.replace("10:0", "11:0"))], ignore_index=True)
    outs = []
    for name in ("a.db", "b.db"):
        e = eng(tmp_path, name); e.replay(rows, "2026-12-08")
        con = sqlite3.connect(tmp_path / name)
        outs.append((con.execute("SELECT user, at, kind, module, event_id, contribution, long_after, state_after, incident_id FROM risk_log ORDER BY id").fetchall(),
                     con.execute("SELECT id, user, trigger, n_evidence FROM incidents ORDER BY id").fetchall()))
    assert outs[0] == outs[1] and len(outs[0][1]) == 2


def test_final_scores_replace_live_ones(tmp_path):
    e = eng(tmp_path)
    e.process(pd.DataFrame([row("A", "1", "2026-12-08 10:00:00"), row("A", "9", "2026-12-08 11:00:00")]), "live")
    e.replay(pd.DataFrame([row("A", "1", "2026-12-08 10:00:00")]), "2026-12-08")          # event 9 is not in the final run
    con = sqlite3.connect(tmp_path / "r.db")
    assert con.execute("SELECT status FROM scored_events WHERE event_id='1'").fetchone()[0] == "final"
    assert con.execute("SELECT status, contribution FROM scored_events WHERE event_id='9'").fetchone() == ("live, not in final", 0.0)


def test_investigation_answer_is_checked():
    from behavior_agent import investigate
    pk = {"incident": {"id": "INC-1", "evidence_count": 3}, "risk_now": {"long_risk": 6.5}}
    good = {"summary": "Three linked events.", "observations": ["3 events"], "relationships": ["same USB"], "compared_with_normal": "new",
            "hypotheses": [{"hypothesis": "could be a project", "innocent": True}], "most_likely": "a change worth checking", "next_steps": ["ask"]}
    assert investigate.validate(good, pk) == []
    assert investigate.validate({**good, "hypotheses": [{"hypothesis": "theft", "innocent": False}]}, pk)
    assert investigate.validate({**good, "summary": "This proves theft of 44 files."}, pk)
    assert investigate.validate({**good, "most_likely": "insider"}, pk)


def test_score_0_100_is_90_exactly_when_a_condition_is_met():
    assert [trigger.score100(p) for p in (0, 0.5, 0.999, 1.0, 2.0, 50)] == [0, 45, 89, 90, 99, 100]
    a = trigger.assess(items(("device", 0, ["usb"], "s1"), ("file", 0.5, ["usb"], "s2")), 0.5 * 3600.0, POL)
    assert trigger.score100(trigger.pressure(a, POL)) < 90 and not trigger.decide(a, None, POL, False)["met"]
    many = items(*[(m, i * 0.2, ["usb"], m) for i, m in enumerate(("device", "file", "http", "email", "volume"))])
    a = trigger.assess(many, 1.0 * 3600.0, POL)
    new = many[-1]
    met = trigger.decide(a, new, POL, False)["met"]
    assert met and trigger.score100(trigger.pressure(a, POL)) >= 90


def test_risk_log_keeps_the_score_after_each_red_event(tmp_path):
    e = eng(tmp_path)
    e.process(pd.DataFrame([row("U1", "a", "2026-12-08 10:00:00", "device", what="USB Connect on PC-1"),
                            row("U1", "b", "2026-12-08 10:10:00", "file"),
                            row("U1", "c", "2026-12-08 10:20:00", "file", alert=0)]))
    con = store.connect(e.db, readonly=True)
    rows = con.execute("SELECT event_id, score_before, score_after FROM risk_log WHERE user='U1' ORDER BY id").fetchall()
    con.close()
    assert [r["event_id"] for r in rows] == ["a", "b"]                   # the ordinary event adds nothing, not even a line
    assert rows[0]["score_before"] == 0 and rows[1]["score_before"] == rows[0]["score_after"] < rows[1]["score_after"]
