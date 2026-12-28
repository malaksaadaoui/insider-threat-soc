"""Which user-days may be learnt as "normal" in a cycle.

  1. window      the window_days days that end quarantine_days before the cycle date: [cycle - 14 - 60, cycle - 14).
                 The last 14 days are never learnt yet: alerts raised on them may still be under investigation.
  2. clean days  a user-day is kept only if the ACTIVE version raised no alert on it (any source, incl. the daily volume
                 token). With an analyst label file, a day whose alerts were ALL judged false_positive is kept, and a day
                 labelled true_positive is always excluded. Without labels: alert-free days only.
  3. split       the last calib_days days of the window are the calibration window (used to calibrate the versions, never
                 trained on); the earlier days are the training days.
  4. user cap    no user may have more than user_cap of the training tokens (whole days are dropped, seeded). With fewer than
                 1 / user_cap users the cap cannot hold, so it is raised to an equal share (1 / n_users) and reported.
Output: the kept days and a curation report (per user: days kept / excluded and why)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent.continual.config import ROOT, ContinualConfig


@dataclass
class Curation:
    train_days: set               # {(user, day)}
    calib_days: set
    window: tuple                 # (first day, last day) inclusive
    calib_window: tuple
    report: dict


def window_bounds(cycle_date: str, cfg: ContinualConfig) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = pd.Timestamp(cycle_date) - pd.Timedelta(days=cfg.quarantine_days)          # exclusive
    start = end - pd.Timedelta(days=cfg.window_days)
    calib_start = end - pd.Timedelta(days=cfg.calib_days)
    return start, calib_start, end


def load_labels(cfg: ContinualConfig) -> pd.DataFrame | None:
    p = Path(cfg.analyst_labels)
    p = p if p.is_absolute() else ROOT / p
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype=str)
    need = {"user", "day", "verdict"}
    if not need <= set(df.columns):
        raise ValueError(f"{p}: needs columns {sorted(need)}")
    df["user"] = df["user"].str.strip().str.upper(); df["verdict"] = df["verdict"].str.strip().str.lower()
    bad = set(df["verdict"]) - {"false_positive", "true_positive"}
    if bad:
        raise ValueError(f"{p}: unknown verdicts {sorted(bad)}")
    return df


def user_cap_limit(counts: dict, cap: float) -> tuple[float, float]:
    """Largest per-user token limit T such that every user <= cap x total after capping. Returns (T, effective cap)."""
    n = np.array(sorted(counts.values()), float)
    if not len(n):
        return 0.0, cap
    eff = max(cap, 1.0 / len(n))
    lo, hi = 0.0, float(n.max())
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid <= eff * np.minimum(n, mid).sum() + 1e-9:
            lo = mid
        else:
            hi = mid
    return lo, eff


def curate(tokens: pd.DataFrame, alerts: pd.DataFrame, cycle_date: str, cfg: ContinualConfig,
           labels: pd.DataFrame | None = None) -> Curation:
    """tokens: user, day of every token (Data Agent data); alerts: user, day, alert of the active version's scores."""
    start, calib_start, end = window_bounds(cycle_date, cfg)
    s, cs, e = start.strftime("%Y-%m-%d"), calib_start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    cnt = tokens.groupby(["user", "day"]).size()
    al = alerts.groupby(["user", "day"])["alert"].sum()
    fp = tp = set()
    if labels is not None:
        fp = set(zip(labels.loc[labels["verdict"] == "false_positive", "user"], labels.loc[labels["verdict"] == "false_positive", "day"]))
        tp = set(zip(labels.loc[labels["verdict"] == "true_positive", "user"], labels.loc[labels["verdict"] == "true_positive", "day"]))
    per_user: dict = {}
    train, calib = {}, set()
    for (u, d), n in cnt.items():
        r = per_user.setdefault(u, {"days_with_data": 0, "before_window": 0, "quarantine": 0, "on_or_after_cycle_date": 0, "excluded_alert": 0,
                                    "excluded_true_positive": 0, "kept_alert_false_positive": 0, "calibration_days": 0,
                                    "training_days": 0, "dropped_by_user_cap": 0, "training_tokens": 0})
        r["days_with_data"] += 1
        if d < s:
            r["before_window"] += 1; continue
        if d >= cycle_date:
            r["on_or_after_cycle_date"] += 1; continue
        if d >= e:
            r["quarantine"] += 1; continue
        if (u, d) in tp:
            r["excluded_true_positive"] += 1; continue
        if al.get((u, d), 0) > 0:
            if (u, d) in fp:
                r["kept_alert_false_positive"] += 1
            else:
                r["excluded_alert"] += 1; continue
        if d >= cs:
            calib.add((u, d)); r["calibration_days"] += 1
        else:
            train[(u, d)] = int(n)
    # user cap on the training tokens
    by_user: dict = {}
    for (u, d), n in train.items():
        by_user.setdefault(u, []).append((d, n))
    limit, eff = user_cap_limit({u: sum(n for _, n in v) for u, v in by_user.items()}, cfg.user_cap)
    rng = np.random.default_rng(cfg.seed)
    kept = set()
    for u in sorted(by_user):
        days = by_user[u]; total = sum(n for _, n in days)
        order = rng.permutation(len(days))
        dropped = set()
        for i in order:
            if total <= limit + 1e-9:
                break
            dropped.add(i); total -= days[i][1]
        for i, (d, n) in enumerate(days):
            if i in dropped:
                per_user[u]["dropped_by_user_cap"] += 1
            else:
                kept.add((u, d)); per_user[u]["training_days"] += 1; per_user[u]["training_tokens"] += n
    tot = sum(r["training_tokens"] for r in per_user.values())
    for r in per_user.values():
        r["training_share"] = round(r["training_tokens"] / tot, 4) if tot else 0.0
    report = {"cycle_date": cycle_date, "window": [s, (end - pd.Timedelta(days=1)).strftime("%Y-%m-%d")],
              "training_window": [s, (calib_start - pd.Timedelta(days=1)).strftime("%Y-%m-%d")],
              "calibration_window": [cs, (end - pd.Timedelta(days=1)).strftime("%Y-%m-%d")],
              "quarantine": [e, (pd.Timestamp(cycle_date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")],
              "analyst_labels": labels is not None, "user_cap": cfg.user_cap, "effective_user_cap": round(eff, 4),
              "user_cap_raised": eff > cfg.user_cap, "training_days": len(kept), "calibration_days": len(calib),
              "training_tokens": int(tot), "per_user": per_user}
    return Curation(kept, calib, (report["window"][0], report["window"][1]), tuple(report["calibration_window"]), report)
