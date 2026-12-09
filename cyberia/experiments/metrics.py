"""Evaluation metrics, identical for every condition.

Ground-truth conventions (both reported):
  action   positives = role "malicious"; negatives = "normal"; "attack_context" tokens are left out (neither class)
  cert     positives = "malicious" + "attack_context" (the CERT r6.2 answer-file convention); negatives = "normal"
Token level: one row per scored model token (http token = one day/category/request type group).
Event level: http requests inherit the score of their token (other modules: token = event).
Volume tokens (one per active day) are evaluated separately at day level, never pooled with event tokens.
Any metric that cannot be computed (no positive or no negative) is None, with the counts that explain why."""
from __future__ import annotations

import numpy as np
import pandas as pd

POS = {"action": {"malicious"}, "cert": {"malicious", "attack_context"}}


def roc_auc(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n):
        return None
    order = np.argsort(np.r_[p, n], kind="mergesort"); ranks = np.empty(len(order)); allv = np.r_[p, n]
    # average ranks for ties
    sv = allv[order]; i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def average_precision(y, s):
    """PR-AUC as average precision (step-wise, ties handled as one threshold)."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    o = np.argsort(-s, kind="mergesort"); y, s = y[o], s[o]
    thr_end = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(y)[thr_end]; fp = (thr_end + 1) - tp
    prec = tp / (tp + fp); rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def binary(df: pd.DataFrame, conv: str, alert_col: str = "alert") -> dict:
    d = df[df["role"].isin(POS[conv] | {"normal"})]
    y = d["role"].isin(POS[conv]).astype(int).to_numpy(); a = d[alert_col].astype(int).to_numpy(); s = d["surprise"].to_numpy()
    tp, fp = int(((a == 1) & (y == 1)).sum()), int(((a == 1) & (y == 0)).sum())
    fn, tn = int(((a == 0) & (y == 1)).sum()), int(((a == 0) & (y == 0)).sum())
    return {"n": int(len(d)), "positives": int(y.sum()), "base_rate": round(float(y.mean()), 5) if len(y) else None,
            "alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None, "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "fpr": round(fp / (fp + tn), 5) if fp + tn else None,
            "roc_auc": None if (r := roc_auc(y, s)) is None else round(r, 4),
            "pr_auc": None if (p := average_precision(y, s)) is None else round(p, 4)}


def distributions(df: pd.DataFrame) -> dict:
    out = {}
    for role, g in df.groupby("role"):
        q = g["surprise"].quantile([.1, .5, .9, .99]).round(3).tolist()
        out[role] = {"n": int(len(g)), "surprise_q10_q50_q90_q99": q, "alert_rate": round(float(g["alert"].mean()), 4)}
    return out


def episodes(df: pd.DataFrame, conv: str = "cert") -> dict:
    """Alert episodes = runs of consecutive calendar days with at least one alert (all event modules + volume)."""
    a = df[df["alert"] == 1].copy()
    if a.empty:
        return {"episodes": 0, "false_episodes": 0, "false_alerts_per_false_episode": None}
    a["day"] = pd.to_datetime(a["timestamp"]).dt.normalize()
    days = sorted(a["day"].unique()); ep, k = {}, 0
    for i, d in enumerate(days):
        if i and (d - days[i - 1]).days > 1:
            k += 1
        ep[d] = k
    a["ep"] = a["day"].map(ep); pos = POS[conv]
    g = a.groupby("ep").agg(true=("role", lambda s: bool(s.isin(pos).any())), n=("role", "size"))
    false_eps = g[~g["true"]]
    return {"episodes": int(len(g)), "false_episodes": int(len(false_eps)),
            "false_alerts_per_false_episode": round(float(false_eps["n"].mean()), 2) if len(false_eps) else None}


def delay(df: pd.DataFrame, truth_events: pd.DataFrame, conv: str) -> dict:
    """Detection delay from the first attack event: (a) to the alerted token's own time, (b) to the end of its day, which
    is when the production service (closed days only) can actually raise it."""
    pos = POS[conv]
    att = truth_events[truth_events["role"].isin(pos)]
    if att.empty:
        return {"attack": False}
    t0 = pd.to_datetime(att["ts_utc"]).dt.tz_localize(None).min()
    hit = df[(df["alert"] == 1) & df["role"].isin(pos)]
    if hit.empty:
        return {"attack": True, "detected": False}
    t1 = pd.to_datetime(hit["timestamp"]).min()
    avail = t1.normalize() + pd.Timedelta(days=1)
    return {"attack": True, "detected": True, "delay_hours_event_time": round((t1 - t0).total_seconds() / 3600, 2),
            "delay_hours_available": round((avail - t0).total_seconds() / 3600, 2)}


def evaluate(scores: pd.DataFrame, truth_events: pd.DataFrame, http_events: pd.DataFrame | None) -> dict:
    ev = scores[scores["module"] != "volume"]; vol = scores[scores["module"] == "volume"]
    n_days = int(pd.to_datetime(ev["timestamp"]).dt.normalize().nunique())
    res = {"employee_days": n_days, "tokens": int(len(ev)), "unknown_role_tokens": int((ev["role"] == "unknown").sum())}
    for conv in POS:
        r = {"all_event_tokens": binary(ev, conv)}
        for m, g in ev.groupby("module"):
            r[m] = binary(g, conv)
        r["firm_alerts_only"] = binary(ev.assign(firm=(ev["alert"] == 1) & ~ev["provisional"]), conv, "firm")
        # event level: http requests take their token's score
        if http_events is not None:
            hs = http_events.merge(ev[ev["module"] == "http"][["event_id", "surprise", "alert"]], on="event_id", how="inner")
            r["http_event_level"] = binary(hs, conv)
            other = ev[ev["module"] != "http"][["role", "surprise", "alert"]]
            r["all_event_level"] = binary(pd.concat([other, hs[["role", "surprise", "alert"]]], ignore_index=True), conv)
        r["volume_day_level"] = binary(vol, conv) if len(vol) else None
        res[conv] = r
    normal = ev[ev["role"] == "normal"]
    fa = normal[normal["alert"] == 1]
    res["false_alerts"] = {"total": int(len(fa)), "per_employee_day": round(len(fa) / n_days, 4) if n_days else None,
                           "provisional": int(fa["provisional"].sum()),
                           "volume_false_alerts": int(((vol["alert"] == 1) & (vol["role"] == "normal")).sum()) if len(vol) else 0}
    res["cold_start_vs_history"] = {}
    for name, g in (("history_lt_roll_days", ev[~ev["history_complete"]]), ("history_ge_roll_days", ev[ev["history_complete"]])):
        nn = g[g["role"] == "normal"]; dd = int(pd.to_datetime(g["timestamp"]).dt.normalize().nunique())
        res["cold_start_vs_history"][name] = {"employee_days": dd, "normal_tokens": int(len(nn)),
                                              "fpr": round(float(nn["alert"].mean()), 5) if len(nn) else None,
                                              "false_alerts_per_day": round(float(nn["alert"].sum()) / dd, 4) if dd else None,
                                              "action": binary(g, "action"), "cert": binary(g, "cert")}
    res["alerts"] = {"total": int(ev["alert"].sum()), "provisional": int(ev["provisional"].sum())}
    res["episodes"] = episodes(scores, "cert")
    res["delay"] = {conv: delay(ev, truth_events, conv) for conv in POS}
    res["distributions"] = distributions(ev)
    res["http_mixed_tokens"] = int(ev.loc[ev["module"] == "http", "mixed"].fillna(False).sum())
    return res
