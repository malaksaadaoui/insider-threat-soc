"""Attention priority: one ordered list of employees to look at (NOT a risk level: risk belongs to another agent), built ONLY from the model's outputs (no written rules).

Why a ranking: the model raises about 0.6 alerts per employee-day even with personal cards, most of them false, and its
alerts on single events do not separate attack days from normal days (population, 2026-12-05: 0.40 firm alerts on
attack days vs 0.66 on normal days). An analyst needs to know WHO to look at first.

What counts, per employee and day (all are outputs of model.pt with the personal card):
  daily activity alert   VOLUME_POINTS when the model's daily-volume token (the day's activity counts compared with the
                         employee's previous 30 days: logons, e-mails, USB connections, files to removable media, uploads ...)
                         raises a FIRM alert. This is the model's strongest day-level signal: 20 % of attack days vs 1.3 % of
                         normal days on the population, and the best day-level recall in reports/experiments/main/REPORT.md
  alert burst            BURST_POINTS when the day's firm event alerts are at least BURST_MIN and more than the employee's own
                         highest day of the previous 30 days (needs 14 days of history); ordinary days with a few alerts
                         earn nothing (with ~0.6 false alerts per employee-day they would add up for everyone)
  provisional alerts     never count (they need history the employee does not have yet)
  recency                each day's points x 0.5 ** (age in days / 7), over the last WINDOW_DAYS days

priority   investigate  score >= 5      review  score >= 2.5      normal  below
These numbers are a written scoring policy over model outputs, reported with every ranking (policy()). The weight of
the daily activity alert was chosen after measuring the model's signals on the simulated population: re-evaluate on
real data before trusting it."""
from __future__ import annotations

import pandas as pd

WINDOW_DAYS = 28
HALF_LIFE_DAYS = 7.0
VOLUME_POINTS = 2.5
BURST_POINTS, BURST_MIN, BURST_LOOKBACK_DAYS, BURST_MIN_HISTORY_DAYS = 1.5, 3, 30, 14
INVESTIGATE, REVIEW = 5.0, 2.5
RANKING_VERSION = "ranking_v2"   # v2 = model outputs only (written rule detectors removed)


def policy() -> dict:
    return {"version": RANKING_VERSION, "inputs": "model outputs only (personal card scores); no written rule detectors",
            "window_days": WINDOW_DAYS, "half_life_days": HALF_LIFE_DAYS,
            "daily_activity_alert_points": VOLUME_POINTS,
            "alert_burst": {"points": BURST_POINTS, "min_firm_alerts": BURST_MIN, "above_own_max_of_previous_days": BURST_LOOKBACK_DAYS,
                            "min_history_days": BURST_MIN_HISTORY_DAYS},
            "priority": {"investigate": f"score >= {INVESTIGATE}", "review": f"score >= {REVIEW}", "normal": f"score < {REVIEW}"}}


def priority(score: float) -> str:
    return "investigate" if score >= INVESTIGATE else "review" if score >= REVIEW else "normal"


COLUMNS = ["user", "day", "firm_alerts", "provisional_alerts", "volume_alert", "burst", "volume_points", "burst_points", "points"]


def day_points(personal: pd.DataFrame) -> pd.DataFrame:
    """Points of every (user, day) with scored activity."""
    if personal is None or personal.empty:
        return pd.DataFrame(columns=COLUMNS)
    prov = personal["provisional"].astype(bool); al = personal["alert"] == 1
    firm = al & ~prov
    ev = personal["module"] != "volume"
    n_firm = personal[firm & ev].groupby(["user", "day"]).size()
    n_prov = personal[al & prov].groupby(["user", "day"]).size()
    vol = personal[firm & ~ev].groupby(["user", "day"]).size()
    days = sorted(personal.groupby(["user", "day"]).size().index)
    day_set = set(days)
    first_day = {}
    for u, d in days:
        first_day.setdefault(u, d)
    out = []
    for u, d in days:
        dd = pd.Timestamp(d)
        f = int(n_firm.get((u, d), 0))
        prior = ((dd - pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(1, BURST_LOOKBACK_DAYS + 1))
        prev = [int(n_firm.get((u, x), 0)) for x in prior if (u, x) in day_set]
        burst = f >= BURST_MIN and f > max(prev, default=0) and (dd - pd.Timestamp(first_day[u])).days >= BURST_MIN_HISTORY_DAYS
        v = bool(vol.get((u, d), 0))
        vp, bp = (VOLUME_POINTS if v else 0.0), (BURST_POINTS if burst else 0.0)
        out.append({"user": u, "day": d, "firm_alerts": f, "provisional_alerts": int(n_prov.get((u, d), 0)), "volume_alert": v,
                    "burst": burst, "volume_points": vp, "burst_points": bp, "points": vp + bp})
    return pd.DataFrame(out, columns=COLUMNS)


def rank(personal: pd.DataFrame, through_day: str, users=None) -> list[dict]:
    end = pd.Timestamp(through_day)
    dp = day_points(personal)
    everyone = sorted(set(users or []) | (set(dp["user"]) if len(dp) else set()))
    res = []
    for u in everyone:
        g = dp[dp["user"] == u].copy() if len(dp) else dp
        if len(g):
            g["age"] = (end - pd.to_datetime(g["day"])).dt.days
            g = g[(g["age"] >= 0) & (g["age"] < WINDOW_DAYS)].copy()
            g["weighted"] = g["points"] * 0.5 ** (g["age"] / HALF_LIFE_DAYS)
        score = float(g["weighted"].sum()) if len(g) else 0.0
        top = g[g["points"] > 0].sort_values("weighted", ascending=False).head(5) if len(g) else g
        res.append({"user": u, "score": round(score, 2), "priority": priority(score),
                    "window": [(end - pd.Timedelta(days=WINDOW_DAYS - 1)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")],
                    "firm_alerts": int(g["firm_alerts"].sum()) if len(g) else 0,
                    "provisional_alerts": int(g["provisional_alerts"].sum()) if len(g) else 0,
                    "daily_activity_alerts": int(g["volume_alert"].sum()) if len(g) else 0,
                    "alert_bursts": int(g["burst"].sum()) if len(g) else 0,
                    "top_days": [{"day": r.day, "points": round(float(r.points), 2), "weighted": round(float(r.weighted), 2),
                                  "firm_alerts": int(r.firm_alerts), "daily_activity_alert": bool(r.volume_alert), "alert_burst": bool(r.burst)}
                                 for r in top.itertuples()]})
    res.sort(key=lambda r: (-r["score"], r["user"]))
    for i, r in enumerate(res, 1):
        r["rank"] = i
    return res
