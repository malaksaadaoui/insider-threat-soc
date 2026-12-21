"""Behavior Agent score (cyberia/behavior_agent/behavior_score.py): stages, ordered chain, own-card rule, CUSUM periods,
causality, reports."""
import json
import random

import pandas as pd
import pytest

from cyberia.behavior_agent import behavior_score as bs
from cyberia.risk import store


# ------------------------------------------------------------------------------------------------ stages
@pytest.mark.parametrize("module,what,top,stage", [
    ("authentication", "Logon on PC-1", "heure", "access"),
    ("device", "USB Connect on PC-1", "x", "preparation"),
    ("file", "file_copy C:\\a\\plan.docx → TO USB", "x", "exfiltration"),
    ("file", "file_open C:\\a\\plan.docx", "x", "collection"),
    ("email", "Send to bob@rival.com [external]", "x", "exfiltration"),
    ("email", "Send to ann@company.com;bob@company.com [BCC]", "uses_bcc", "collection"),   # internal BCC: data stays inside
    ("email", "Send to ann@company.com", "x", "access"),
    ("email", "View from ann@company.com", "x", "collection"),
    ("http", "1 web request(s) in this hour: dropbox.com", "is_upload", "exfiltration"),
    ("http", "3 web request(s) in this hour: jobs.example", "x", "preparation"),
    ("volume", "Daily summary", "file_to_removable_day_log1p", "exfiltration"),
    ("volume", "Daily summary", "file_from_removable_day_log1p", "collection"),
    ("volume", "Daily summary", "device_day_log1p", "preparation"),
    ("volume", "Daily summary", "authentication_day_log1p", "access"),
])
def test_stage_of_reads_facts(module, what, top, stage):
    assert bs.stage_of(module, what, top) == stage


def test_source_of_daily_summary_follows_its_feature():
    assert bs.source_of("volume", "file_to_removable_day_log1p") == "file"
    assert bs.source_of("volume", "zzz") == "volume"
    assert bs.source_of("email", "anything") == "email"


def test_distinct_ordered_stages_counts_the_best_ordered_chain():
    a, p, c, e = range(4)
    assert bs.distinct_ordered_stages([]) == 0
    assert bs.distinct_ordered_stages([a, p, c, e]) == 4
    assert bs.distinct_ordered_stages([e, c, p, a]) == 1           # all four seen, but never in order
    assert bs.distinct_ordered_stages([a, a, c, a, e]) == 3        # repeats do not count twice
    assert bs.distinct_ordered_stages([c, a, p, e]) == 3           # a -> p -> e


# ------------------------------------------------------------------------------------------------ synthetic risk.db
DAYS = pd.date_range("2026-01-01", periods=120).strftime("%Y-%m-%d").tolist()
ATTACK = DAYS[90:105]


def _ev(user, eid, day, hour, module, what, contribution, card="personal", top="x"):
    ts = f"{day} {hour:02d}:00:00"
    return {"module": module, "event_id": eid, "user": user, "ts": ts, "t": pd.Timestamp(ts).timestamp(), "day": day,
            "status": "final", "card_source": card, "top_feature": top, "what": what, "keys": "[]", "reliability": 1.0,
            "contribution": contribution, "version": "v", "surprise": 1.0, "event_risk": 0.99, "alert": int(contribution > 0)}


def synthetic_events(days=DAYS, seed=7):
    """A, B, C: one ordinary event a day and a stray red event now and then. A: a 15-day attack climbing the 4 stages.
    NEW: a new employee scored only against the starting scale (no own card) with an alert storm."""
    rng = random.Random(seed)
    rows, n = [], 0
    for d in days:
        for u in ("A", "B", "C"):
            n += 1; rows.append(_ev(u, f"o{n}", d, 9, "authentication", f"Logon on PC-{u}", 0.0))
            if rng.random() < 0.12:
                n += 1; rows.append(_ev(u, f"r{n}", d, 10, "authentication", f"Logon on PC-{u}", 1.0))
        if d in ATTACK:
            for k, (m, w) in enumerate((("authentication", "Logon on PC-A"), ("device", "USB Connect on PC-A"),
                                        ("file", "file_open C:\\x\\secret.docx"), ("file", "file_copy C:\\x\\secret.docx → TO USB"))):
                n += 1; rows.append(_ev("A", f"a{n}", d, 11 + k, m, w, 2.5))
        n += 1; rows.append(_ev("NEW", f"n{n}", d, 9, "file", "file_copy C:\\y → TO USB", 3.0, card="start scale"))
    return rows


def write_db(path, rows):
    con = store.connect(path)
    cols = list(rows[0])
    con.executemany(f"INSERT INTO scored_events({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                    [tuple(r[c] for c in cols) for r in rows])
    con.commit()
    con.close()


def daily_of(tmp_path, rows, name="r.db"):
    p = tmp_path / name
    write_db(p, rows)
    con = store.connect(p)
    try:
        ev, days = bs._evidence(con)
    finally:
        con.close()
    return bs.compute(ev, days), ev


def test_no_personal_card_means_no_behaviour_day(tmp_path):
    daily, ev = daily_of(tmp_path, synthetic_events())
    assert "NEW" not in set(daily["user"])
    assert "NEW" not in set(ev["user"])


def test_lasting_attack_opens_one_suspicious_period_with_its_stages(tmp_path):
    daily, ev = daily_of(tmp_path, synthetic_events())
    a = daily[daily["user"] == "A"].set_index("day")
    assert a.loc[ATTACK[-1], "ba_flag"]                                   # the drift reached the alarm line
    pid = a.loc[ATTACK[-1], "period_id"]
    assert pid and pid.startswith("PER-A-")
    start = pid.removeprefix("PER-A-")
    assert DAYS[85] <= start <= ATTACK[0]                                 # the change point is at (or just before) the attack
    assert a.loc[ATTACK[-1], "stages"] == 4
    assert a.loc[ATTACK[-1], "ba_score"] > a.loc[DAYS[80], "ba_score"]
    assert a.loc[DAYS[80], "ba_score"] == a.loc[DAYS[80], "ba_score"]     # scored (a reference exists), not NaN
    assert pd.isna(daily[daily["day"] == DAYS[0]]["ba_score"]).all()     # first day: no reference yet, not scored
    pers = bs.periods(daily, ev)
    pa = [p for p in pers if p["user"] == "A" and p["period_id"] == pid][0]
    assert [s["stage"] for s in pa["stages"]] == list(bs.STAGES)
    assert pa["stages_in_order"] == 4 and pa["evidence_count"] >= 4 * len(ATTACK)
    assert pa["open"] is False                                            # the drift came back down before the last day
    assert all(e["stage"] in bs.STAGES for e in pa["evidence"]) and len(pa["evidence"]) <= 12


def test_stray_red_events_give_rare_one_stage_alarms_not_scenarios(tmp_path):
    daily, _ = daily_of(tmp_path, synthetic_events())
    others = daily[daily["user"].isin(["B", "C"])]
    # a chance cluster of stray events can touch the alarm line (that is what a CUSUM is for), but rarely, and it
    # never reads as a scenario: one stage, where the attack climbs all four
    assert others["ba_flag"].mean() < 0.05
    assert others["stages"].max() <= 1
    a = daily[daily["user"] == "A"]
    assert a["ba_flag"].sum() > others.groupby("user")["ba_flag"].sum().max()


def test_period_closes_after_the_behaviour_stops(tmp_path):
    daily, _ = daily_of(tmp_path, synthetic_events())
    a = daily[daily["user"] == "A"].set_index("day")
    pid = a.loc[ATTACK[-1], "period_id"]
    after = a.loc[a.index > ATTACK[-1]]
    closed = after[after["drift"] == 0]
    assert len(closed), "the drift must come back to 0 once the attack stops"
    # held at the alarm line, the drift drains in at most h/k = 8 quiet days of one sd (a few more with stray events)
    assert (pd.Timestamp(closed.index[0]) - pd.Timestamp(ATTACK[-1])).days <= 12
    assert not (after["period_id"] == pid).loc[closed.index[0]:].any()


def test_scores_are_causal(tmp_path):
    rows = synthetic_events()
    cut = DAYS[97]                                                         # in the middle of the attack
    full, _ = daily_of(tmp_path, rows, "full.db")
    part, _ = daily_of(tmp_path, [r for r in rows if r["day"] <= cut], "part.db")
    cols = ["user", "day", "evidence", "drift", "ba_flag", "stages", "sources", "ba_stat", "ba_score", "model_score", "model_flag"]
    f = full[full["day"] <= cut][cols].reset_index(drop=True)
    p = part[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(f, p)                                    # later days never change an earlier score


def test_update_writes_daily_periods_and_one_report_per_material_change(tmp_path):
    p = tmp_path / "risk.db"
    write_db(p, synthetic_events())
    r1 = bs.update("t", db=p)
    assert r1["periods"] >= 1 and r1["reports"] == r1["periods"]
    r2 = bs.update("t", db=p)
    assert r2["reports"] == 0                                              # nothing new: no new report
    con = store.connect(p)
    try:
        assert con.execute("SELECT COUNT(*) FROM ba_daily").fetchone()[0] == r1["days"]
        body = json.loads(con.execute("SELECT body FROM ba_reports LIMIT 1").fetchone()[0])
        assert body["report_id"].startswith("BAR-") and body["version"] == bs.VERSION
        assert {"period_id", "stages", "evidence", "ba_score_peak", "model_score_peak", "last_evidence_at"} <= set(body)
    finally:
        con.close()
