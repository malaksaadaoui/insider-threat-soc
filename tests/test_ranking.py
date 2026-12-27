"""Model-only risk ranking (behavior_agent/ranking.py) and the choice of who gets an LLM report."""
from __future__ import annotations

import pandas as pd

from behavior_agent import ranking

START = pd.Timestamp("2026-01-01 10:00")


def tokens(user, day, n=1, module="email", alert=0, provisional=False):
    ts = START + pd.Timedelta(days=day)
    return [{"user": user, "module": module, "event_id": f"{user}-{module}-{day}-{i}-{alert}", "timestamp": ts,
             "day": ts.strftime("%Y-%m-%d"), "alert": alert, "provisional": provisional} for i in range(n)]


def frame(*parts):
    return pd.DataFrame([r for p in parts for r in p])


def day(d):
    return (START + pd.Timedelta(days=d)).strftime("%Y-%m-%d")


def test_quiet_employee_is_normal():
    p = frame(*[tokens("ALICE", d, 5) for d in range(30)])
    r = ranking.rank(p, day(29))[0]
    assert r["score"] == 0 and r["priority"] == "normal"


def test_firm_daily_activity_alert_gives_review_today():
    p = frame(*[tokens("ALICE", d, 5) for d in range(30)], tokens("ALICE", 29, 1, module="volume", alert=1))
    r = ranking.rank(p, day(29))[0]
    assert r["score"] == ranking.VOLUME_POINTS and r["priority"] == "review" and r["daily_activity_alerts"] == 1


def test_provisional_alerts_never_count():
    p = frame(*[tokens("ALICE", d, 5) for d in range(30)],
              tokens("ALICE", 29, 1, module="volume", alert=1, provisional=True),
              tokens("ALICE", 29, 10, alert=1, provisional=True))
    r = ranking.rank(p, day(29))[0]
    assert r["score"] == 0 and r["provisional_alerts"] == 11


def test_points_fade_with_a_7_day_half_life_and_leave_the_window():
    p = frame(*[tokens("ALICE", d, 5) for d in range(60)], tokens("ALICE", 10, 1, module="volume", alert=1))
    assert ranking.rank(p, day(17))[0]["score"] == round(ranking.VOLUME_POINTS * 0.5, 2)
    assert ranking.rank(p, day(10 + ranking.WINDOW_DAYS))[0]["score"] == 0


def test_ordinary_alerts_do_not_add_up():
    # 2 firm alerts every day: below the burst minimum, never more than the employee's own previous days
    p = frame(*[tokens("ALICE", d, 3) + tokens("ALICE", d, 2, alert=1) for d in range(40)])
    assert ranking.rank(p, day(39))[0]["score"] == 0


def test_alert_burst_above_the_employees_own_maximum():
    p = frame(*[tokens("ALICE", d, 3) + tokens("ALICE", d, 1, alert=1) for d in range(30)], tokens("ALICE", 29, 5, alert=1))
    r = ranking.rank(p, day(29))[0]
    assert r["alert_bursts"] == 1 and r["score"] == ranking.BURST_POINTS


def test_no_burst_without_enough_history():
    p = frame(*[tokens("ALICE", d, 3) for d in range(5)], tokens("ALICE", 4, 6, alert=1))
    assert ranking.rank(p, day(4))[0]["alert_bursts"] == 0


def test_daily_activity_alert_and_burst_together_mean_investigate():
    p = frame(*[tokens("ALICE", d, 3) for d in range(30)], tokens("BOB", 0, 1),
              tokens("ALICE", 28, 1, module="volume", alert=1), tokens("ALICE", 28, 4, alert=1),
              tokens("ALICE", 29, 1, module="volume", alert=1))
    r = ranking.rank(p, day(29), users=["ALICE", "BOB", "CAROL"])
    assert [x["user"] for x in r][0] == "ALICE" and r[0]["priority"] == "investigate"
    assert {x["user"] for x in r} == {"ALICE", "BOB", "CAROL"} and [x["rank"] for x in r] == [1, 2, 3]


def test_policy_has_no_rules():
    txt = str(ranking.policy()).lower()
    assert "no written rule" in txt and "rule_hits" not in txt
