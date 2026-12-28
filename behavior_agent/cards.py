"""Personal cards: each employee's own error scale, learnt from their clean days (no training, calibration only).

Why: the trained package has a personal error scale for each of its 4000 CERT users only. Every employee of this company
is unknown to it and gets the module-wide scale, so an employee whose normal behaviour is simply further from CERT's than
average raises alerts every day (measured: about 0.7 false alerts per employee-day, reports/experiments/main/REPORT.md).

What a card is: for every module and every model input, the typical size of this employee's reconstruction error. The
surprise of a token is its error divided by this scale (model_errors.ErrorScorer.surprise), so a card changes what counts
as "unexpected for this person"; the alert threshold stays the model's own per-module threshold (99.9 % calibration
quantile, config alert_thresholds_fit): a per-person 99.9 % quantile would need thousands of clean events per person.

Formula: the training notebook's own per-user scale (fusion notebook, cells 13 and 15, USER_SHRINK = 50, ADAPT_CLIP = 10):
    group = (sum of clipped errors of the group's other REAL members + 50 * start) / (their events + 50)
    card  = (sum of the employee's clipped errors                      + 50 * group) / (their events + 50)
start = the package's scale for this employee (the module-wide scale for anyone it does not know). With no clean history
the card IS the start scale, i.e. exactly what the package does today; it moves toward the employee's own errors as clean
events accumulate (after 50 events of a module, half of the card is their own).

Which days are learnt from (the safeguards; the training notebook disabled its rolling scale because it slowly absorbed
insiders' changes, and the earlier experiment here absorbed 16 % of attack tokens without these):
  * only CLEAN days: no firm (non-provisional) model alert with the card in force that day, on any source, including
    the model's daily-activity token (the day's counts compared with the previous 30 days);
  * only days in [d - 60, d - 14] for the card used on day d: a 14-day quarantine, so a change that starts today is judged
    against a card from before it for two weeks, and alerts have time to be looked at before anything is learnt;
  * each error is clipped at 10x the start scale, so one extreme event cannot inflate a card;
  * the group part only uses REAL employees (behavior_agent/employees.py): simulated employees never calibrate real people.
Everything is causal (day d only uses days before it) and recomputed from the stored errors on every run.

No personal card -> no score (2026-12-08, administrator's rule): an employee's events are scored only on days when they
have a personal card in force (at least one clean day of their own in [d - 60, d - 14]). Before that, the model still
reads their events in the background (it is how the card is learnt: errors and clean days), but nothing is given out:
no score, no alert, no risk (column scored = False, scores empty). has_card() is the one rule, used by live scoring too."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from behavior_agent import history

USER_SHRINK = 50          # fusion notebook: weight of the starting scale, in events
ADAPT_CLIP = 10.0         # fusion notebook: errors clipped at 10x the scale
WINDOW_DAYS = 60          # fusion notebook ADAPT_DAYS
QUARANTINE_DAYS = 14      # notebook ADAPT_LAG was 7; 14 here so that alerts can be checked before they are learnt
CARD_VERSION = "card_v1"


def has_card(clean_days_used) -> bool:
    """The employee has a personal card in force (at least one clean day of their own learnt)."""
    try:
        return int(clean_days_used) > 0
    except (TypeError, ValueError):
        return False


def start_scale(scorer, user: str) -> tuple[np.ndarray, np.ndarray]:
    """The package's scale for this employee: own CERT scale if known, else module-wide (adaptive off, as in scoring)."""
    ui = scorer.uix.get(user, -1)
    if ui >= 0:
        return scorer.z["scale_dim"][ui].astype(np.float64), scorer.z["scale_time"][ui].astype(np.float64)
    return scorer.gd.astype(np.float64), scorer.gt.astype(np.float64)


class _Acc:
    """Clipped error sums of one clean day: per module and feature, plus counts."""
    __slots__ = ("sd", "n", "st", "nt")

    def __init__(self, M, F):
        self.sd, self.n, self.st, self.nt = np.zeros((M, F)), np.zeros(M), np.zeros(M), np.zeros(M)


def _day_sums(rows, err, clip_d, clip_t, M, F) -> _Acc:
    a = _Acc(M, F)
    mod, timed = err["mod"][rows], err["timed"][rows]
    ed = np.minimum(err["e_dim"][rows].astype(np.float64), clip_d[mod])
    et = np.minimum(err["e_time"][rows].astype(np.float64), clip_t[mod])
    for k in np.unique(mod):
        w = mod == k
        a.sd[k] += ed[w].sum(0); a.n[k] += w.sum()
        wt = w & (timed > 0)
        a.st[k] += et[wt].sum(); a.nt[k] += wt.sum()
    return a


def _window_sum(accs: dict, lo: pd.Timestamp, hi: pd.Timestamp, M, F) -> tuple[_Acc, int]:
    tot, days = _Acc(M, F), 0
    for d, a in accs.items():
        if lo <= d <= hi:
            tot.sd += a.sd; tot.n += a.n; tot.st += a.st; tot.nt += a.nt; days += 1
    return tot, days


def _card(own: _Acc, grp: _Acc, start_d, start_t):
    k = USER_SHRINK
    g_d = (grp.sd + k * start_d) / (grp.n + k)[:, None]
    g_t = (grp.st + k * start_t) / (grp.nt + k)
    c_d = (own.sd + k * g_d) / (own.n + k)[:, None]
    c_t = (own.st + k * g_t) / (own.nt + k)
    return c_d.astype(np.float32), c_t.astype(np.float32)


def explain(scorer, mod, timed, e_dim, e_time, sd, st, sd0, st0, k: int = 5) -> list[str]:
    """For every token, the k inputs with the largest value log1p(error / ruler), as JSON
    [[input, error, ruler used (card), generic ruler, value], ...]. The surprise is the mean of the top-3 values."""
    cfg = scorer.cfg; dims = cfg["model_args"]["mod_dims"]; out = []
    for i in range(len(mod)):
        m = int(mod[i]); d = int(dims[m]); names = list(cfg["scaler"][scorer.mods[m]]["features"])[:d]
        err, rul, gen = list(e_dim[i, :d]), list(sd[i, :d]), list(sd0[i, :d])
        if timed[i] > 0:
            names.append("heure"); err.append(e_time[i]); rul.append(st[i]); gen.append(st0[i])
        v = np.log1p(np.asarray(err, np.float64) / np.asarray(rul, np.float64))
        o = np.argsort(-v)[:k]
        out.append(json.dumps([[names[j], round(float(err[j]), 5), round(float(rul[j]), 5), round(float(gen[j]), 5),
                                round(float(v[j]), 3)] for j in o]))
    return out


def compute(scores: pd.DataFrame, err: dict, registry: dict, first_seen: dict, scorer,
            window: int = WINDOW_DAYS, quarantine: int = QUARANTINE_DAYS, arrays_out: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """scores: ScoreStore.all_scores() (default-scale scores); err: ScoreStore.all_errors() (same order).
    -> (personal scores, one row per token; cards in force for the next day, per employee)."""
    s = scores.reset_index(drop=True).copy()
    if len(s) != len(err["mod"]) or not (s["event_id"].to_numpy() == np.asarray(err["event_id"])).all():
        raise ValueError("scores and errors are not aligned")
    if s.empty:
        return s, {}
    cfg = scorer.cfg; M, F = len(cfg["modules"]), cfg["f_max"]
    roll = history.roll_days(); classes = history.feature_classes()
    s["day_ts"] = pd.to_datetime(s["timestamp"]).dt.normalize()
    first = {u: pd.Timestamp(t).normalize() for u, t in first_seen.items()}
    users = sorted(s["user"].unique())
    start = {u: start_scale(scorer, u) for u in users}
    clip = {u: (ADAPT_CLIP * start[u][0], ADAPT_CLIP * start[u][1]) for u in users}
    reg = {u: registry.get(u, {"origin": "real", "group": "company"}) for u in users}
    peers = {u: [v for v in users if v != u and reg[v]["origin"] == "real" and reg[v]["group"] == reg[u]["group"]] for u in users}
    accs = defaultdict(dict)                     # user -> {day: _Acc} of clean days
    out = {c: np.empty(len(s), dtype=object) for c in ("card_source",)}
    num = {c: np.zeros(len(s)) for c in ("surprise", "event_risk", "alert", "card_events", "card_days", "group_events")}
    expl = np.empty(len(s), dtype=object)
    top = np.empty(len(s), dtype=object); prov = np.zeros(len(s), bool); hist_days = np.zeros(len(s), int); clean_col = np.zeros(len(s), bool)
    groups = s.groupby(["day_ts", "user"], sort=True).indices
    for (d, u), rows in groups.items():
        rows = np.sort(rows)
        lo, hi = d - pd.Timedelta(days=window), d - pd.Timedelta(days=quarantine)
        own, ndays = _window_sum(accs[u], lo, hi, M, F)
        grp = _Acc(M, F)
        for v in peers[u]:
            a, _ = _window_sum(accs[v], lo, hi, M, F)
            grp.sd += a.sd; grp.n += a.n; grp.st += a.st; grp.nt += a.nt
        c_d, c_t = _card(own, grp, *start[u])
        mod = err["mod"][rows]
        res = scorer.surprise(mod, err["timed"][rows], err["e_dim"][rows], err["e_time"][rows], c_d[mod], c_t[mod])
        expl[rows] = explain(scorer, mod, err["timed"][rows], err["e_dim"][rows], err["e_time"][rows], c_d[mod], c_t[mod],
                             start[u][0][mod], start[u][1][mod])
        num["surprise"][rows] = res["surprise"].to_numpy(); num["event_risk"][rows] = res["event_risk"].to_numpy()
        num["alert"][rows] = res["alert"].to_numpy(); top[rows] = res["top_feature"].to_numpy()
        num["card_events"][rows] = own.n[mod]; num["group_events"][rows] = grp.n[mod]; num["card_days"][rows] = ndays
        out["card_source"][rows] = np.where(own.n[mod] > 0, "personal", np.where(grp.n[mod] > 0, "group", "start scale"))
        hd = int((d - first.get(u, s.loc[rows, "day_ts"].min())).days); hist_days[rows] = hd
        cls = np.array([("immediate" if f == "heure" else classes.get(m, {}).get(f, "immediate")) for m, f in zip(s.loc[rows, "module"], res["top_feature"])])
        p = (res["alert"].to_numpy() == 1) & (hd < roll) & np.isin(cls, ["short", "long"])
        prov[rows] = p
        firm = (res["alert"].to_numpy() == 1) & ~p
        clean = not firm.any()
        clean_col[rows] = clean
        if clean:
            accs[u][d] = _day_sums(rows, err, *clip[u], M, F)
    p = s[["module", "event_id", "user", "timestamp"]].copy()
    p["day"] = s["day_ts"].dt.strftime("%Y-%m-%d")
    p["surprise"] = num["surprise"].astype(np.float32); p["event_risk"] = num["event_risk"].astype(np.float32)
    p["alert"] = num["alert"].astype(np.int8); p["top_feature"] = top
    p["base_surprise"], p["base_event_risk"], p["base_alert"], p["base_top_feature"] = s["surprise"], s["event_risk"], s["alert"], s["top_feature"]
    p["card_source"] = out["card_source"]; p["card_events"] = num["card_events"].astype(int); p["group_events"] = num["group_events"].astype(int)
    p["card_days"] = num["card_days"].astype(int); p["history_days"] = hist_days; p["provisional"] = prov; p["clean_day"] = clean_col
    p["explain"] = expl
    # no personal card that day -> no score given out (the clean-day logic above already used the internal scores)
    scored = num["card_days"] > 0
    p["scored"] = scored
    for c in ("surprise", "event_risk", "base_surprise", "base_event_risk"):
        p[c] = p[c].astype("float32").where(scored)
    for c in ("alert", "base_alert"):
        p[c] = np.where(scored, p[c], 0).astype(np.int8)
    p["provisional"] = p["provisional"] & scored
    for c in ("top_feature", "base_top_feature", "explain"):
        p[c] = p[c].where(scored, "")
    # cards in force tomorrow (for the reports)
    nxt = s["day_ts"].max() + pd.Timedelta(days=1)
    lo, hi = nxt - pd.Timedelta(days=window), nxt - pd.Timedelta(days=quarantine)
    cards = {}
    for u in users:
        own, ndays = _window_sum(accs[u], lo, hi, M, F)
        grp = _Acc(M, F)
        for v in peers[u]:
            a, _ = _window_sum(accs[v], lo, hi, M, F)
            grp.sd += a.sd; grp.n += a.n; grp.st += a.st; grp.nt += a.nt
        c_d, c_t = _card(own, grp, *start[u])
        if arrays_out is not None:              # the rulers in force tomorrow, for live scoring during that day
            arrays_out[u] = (c_d, c_t)
        sd0, _ = start[u]; dims = cfg["model_args"]["mod_dims"]
        su = p[p["user"] == u]
        cards[u] = {
            "version": CARD_VERSION, "in_force_from": nxt.strftime("%Y-%m-%d"),
            "learnt_from_days": [lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d")], "clean_days_used": int(ndays),
            "group": reg[u]["group"],     # the employee's origin (real / simulated) is NOT in the card: the card goes to the LLM
            "days_scored": int(su["day"].nunique()), "clean_days_total": int(su.loc[su["clean_day"], "day"].nunique()),
            "start": "own CERT scale" if scorer.uix.get(u, -1) >= 0 else "module-wide scale of the trained model (unknown employee)",
            "modules": {m: {"own_events": int(own.n[k]), "group_events": int(grp.n[k]),
                            "own_weight": round(float(own.n[k] / (own.n[k] + USER_SHRINK)), 3),
                            "scale_vs_start": round(float(np.mean(c_d[k, :dims[k]] / sd0[k, :dims[k]])), 3)}
                        for k, m in enumerate(cfg["modules"])},
        }
    return p, cards


def policy() -> dict:
    return {"version": CARD_VERSION, "user_shrink_events": USER_SHRINK, "error_clip_x_start_scale": ADAPT_CLIP,
            "window_days": WINDOW_DAYS, "quarantine_days": QUARANTINE_DAYS,
            "clean_day": "no firm (non-provisional) model alert with the card in force, on any source",
            "threshold": "the model's own per-module alert threshold (alert_thresholds_fit), unchanged"}
