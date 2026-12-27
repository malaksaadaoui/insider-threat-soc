"""How much employee history each model input needs, and whether a scored token had it.

The frozen model is NOT blocked for a new employee: every token is scored from the first day. What changes is how far an
alert can be trusted. Three classes of inputs (from the definitions in the training preprocessing):
  immediate   computed from the event itself or from the same day (activity, sizes, counts, file type, hour, session length)
  short       compares with the employee's own previous events (time since previous event, first-time PC / path / domain /
              recipient): biased toward "new" while the employee's own history is short
  long        needs the previous 30 days: n_prev30d_log1p (authentication, email) and every volume *_vs30d feature, whose
              baseline is divided by 30 even when fewer days exist (inference.volume_features)
The only history length used is the model's own constant (config volume.roll_days = 30, the window of these features);
no other waiting period is introduced. A token's alert is PROVISIONAL when its most unexpected input (top_feature) is a
short- or long-history input and the employee has less than roll_days days of collected history: missing history is then
the most likely reason for the alert, and it must not be read as evidence of malicious behaviour."""
from __future__ import annotations

import re

import pandas as pd

from behavior_agent import artifacts

LONG_RX = re.compile(r"vs30d|n_prev30d")
SHORT_RX = re.compile(r"new_|novel|first_time|gap_prev|has_prev|has_previous|gap_log|pc_changed|is_primary_pc")


def feature_class(feature: str) -> str:
    if LONG_RX.search(feature):
        return "long"
    if SHORT_RX.search(feature):
        return "short"
    return "immediate"


def feature_classes() -> dict:
    cfg = artifacts.load().model_config
    return {m: {f: feature_class(f) for f in cfg["scaler"][m]["features"]} for m in cfg["modules"]}


def roll_days() -> int:
    return int(artifacts.load().model_config["volume"]["roll_days"])


def annotate(scores: pd.DataFrame, first_seen: dict | None = None) -> pd.DataFrame:
    """Add history_days (days since the employee's first collected event, from first_seen or the scores themselves),
    history_complete (history_days >= roll_days), top_feature_class and provisional to a score table."""
    s = scores.copy()
    day = pd.to_datetime(s["timestamp"]).dt.normalize()
    first = {u: pd.Timestamp(t).normalize() for u, t in (first_seen or {}).items()}
    start = s["user"].map(first) if first else None
    if start is None or start.isna().any():
        own = day.groupby(s["user"]).transform("min")
        start = own if start is None else start.fillna(own)
    s["history_days"] = (day - start).dt.days.astype(int)
    s["history_complete"] = s["history_days"] >= roll_days()
    fc = feature_classes()
    s["top_feature_class"] = [("immediate" if f == "heure" else fc.get(m, {}).get(f, "immediate")) for m, f in zip(s["module"], s["top_feature"])]
    s["provisional"] = (s["alert"] == 1) & ~s["history_complete"] & s["top_feature_class"].isin(["short", "long"])
    return s


def summary(scores: pd.DataFrame) -> dict:
    a = scores[scores["alert"] == 1]
    return {"roll_days": roll_days(),
            "rule": "an alert is provisional when its most unexpected input needs employee history (previous events, first-time "
                    f"novelty, or the {roll_days()}-day window) and the employee has less than {roll_days()} days of history",
            "alerts": int(len(a)), "provisional_alerts": int(a["provisional"].sum()) if len(a) else 0,
            "history_days_max": int(scores["history_days"].max()) if len(scores) else 0,
            "history_complete": bool(len(scores) and scores["history_complete"].iloc[-1])}


def first_seen(events: pd.DataFrame) -> dict:
    """First collected activity of each employee (all sources), the start of their history."""
    if events.empty:
        return {}
    ev = events[events["module"] != "volume"]
    return pd.to_datetime(ev["timestamp"]).groupby(ev["user"]).min().to_dict()

