"""Evaluation against the generators' labels (simulated employees only; labels are never given to the model,
the ranking or the LLM; there are no written rules).

    python -m behavior_agent.pipeline evaluate [--dataset unified] [--through-day YYYY-MM-DD]

Reads what the last pipeline run wrote (personal_scores.csv, _run_summary.json) and answers:
  1. events   model alerts on malicious vs normal events, with the personal card and with the module-wide scale
              ('attack_context' events, e.g. job-search browsing before a theft, are neither positive nor negative)
  2. days     for each insider, which days with malicious activity earned ranking points from the model
              (daily-activity alert or alert burst), and how many such days honest employees have
  3. ranking  recomputed for every day as the daily run would have produced it: the first day each insider reached
              'review' / 'investigate' after their first malicious event, and how many days employees WITHOUT malicious or
              attack-context activity in the ranking window were ranked 'review' or above (false priority days)
Synthetic results do not prove real-world performance."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from behavior_agent import artifacts, ranking
from behavior_agent.preprocess import fusion


def _auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def _event_table(sc: pd.DataFrame, alert_col: str, risk_col: str) -> list[dict]:
    rows = []
    for m, g in list(sc.groupby("module")) + [("all (excl. volume)", sc)]:
        a, y = g[alert_col] == 1, g["label"] == 1
        tp, fp, fn, tn = int((a & y).sum()), int((a & ~y).sum()), int((~a & y).sum()), int((~a & ~y).sum())
        auc = _auc(g["label"], g[risk_col])
        rows.append({"source": m, "tokens": int(len(g)), "malicious": int(y.sum()), "alerts": int(a.sum()), "true_alerts": tp,
                     "false_alerts": fp, "missed": fn, "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                     "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                     "false_alert_rate_on_normal": round(fp / (fp + tn), 4) if fp + tn else None,
                     "auc_event_risk": None if auc is None else round(auc, 3)})
    return rows


def evaluate(dataset: str = "unified", through_day: str | None = None) -> dict:
    from behavior_agent.pipeline import DEFAULT_PATH_ADAPTER, labels_path
    d = artifacts.ROOT / "data" / "pipeline" / dataset
    rp = artifacts.ROOT / "reports" / dataset
    summary = json.loads((rp / "_run_summary.json").read_text(encoding="utf-8"))
    through = through_day or summary["through_day"]
    labels = pd.read_csv(labels_path(dataset), dtype=str, keep_default_na=False)
    labels["user"] = labels["user"].str.strip().str.upper()
    mal, ctx = set(labels.loc[labels["label"] == "malicious", "id"]), set(labels.loc[labels["label"] == "attack_context", "id"])
    labelled = set(labels["user"])
    personal = pd.read_csv(d / "personal_scores.csv", dtype={"event_id": str}, parse_dates=["timestamp"])
    personal["provisional"] = personal["provisional"].astype(str).str.lower() == "true"
    personal = personal[(personal["user"].isin(labelled)) & (personal["day"] <= through)].copy()

    built = fusion.build_all(d, path_adapter=DEFAULT_PATH_ADAPTER)
    http_src = {}
    if "http" in built["modules"] and len(built["modules"]["http"]):
        h = built["modules"]["http"]; http_src = dict(zip(h["event_id"].astype(str), h["source_ids"]))

    def role(m, eid):
        ids = http_src.get(eid, []) if m == "http" else [eid]
        if any(i in mal for i in ids):
            return "malicious"
        if any(i in ctx for i in ids):
            return "attack_context"
        return "normal"
    personal["role"] = [role(m, e) for m, e in zip(personal["module"], personal["event_id"].astype(str))]
    ev = personal[(personal["module"] != "volume") & (personal["role"] != "attack_context")].copy()
    ev["label"] = (ev["role"] == "malicious").astype(int)
    events = {"personal_card": _event_table(ev, "alert", "event_risk"), "module_wide_scale": _event_table(ev, "base_alert", "base_event_risk"),
              "firm_alerts_per_employee_day_on_normal_days": {}}
    mal_days = set(zip(ev.loc[ev["label"] == 1, "user"], ev.loc[ev["label"] == 1, "day"]))
    nd = personal[[(u, dd) not in mal_days for u, dd in zip(personal["user"], personal["day"])]]
    for col, name in (("alert", "personal_card"), ("base_alert", "module_wide_scale")):
        firm = (nd[col] == 1) & ~(nd["provisional"] if col == "alert" else False)
        per_day = firm.groupby([nd["user"], nd["day"]]).sum()
        events["firm_alerts_per_employee_day_on_normal_days"][name] = round(float(per_day.mean()), 3) if len(per_day) else None

    # days: which days earned ranking points from the model
    mal_events = labels[labels["label"] == "malicious"]
    insiders = sorted(mal_events["user"].unique())
    honest = sorted(labelled - set(insiders))
    pts = ranking.day_points(personal)
    pts = pts[pts["points"] > 0]
    point_days = {(u, dd): (bool(v), bool(b)) for u, dd, v, b in zip(pts["user"], pts["day"], pts["volume_alert"], pts["burst"])}
    mal_ev_days = mal_events.assign(day=pd.to_datetime(mal_events["ts_utc"], utc=True, format="ISO8601").dt.strftime("%Y-%m-%d"))
    days_out = {"insiders": {}, "honest_employees_days_with_points": {}}
    for u, g in mal_ev_days.groupby("user"):
        md = sorted(g["day"].unique())
        days_out["insiders"][u] = {"days_with_malicious_activity": len(md),
                                   "of_which_with_points": sum(1 for x in md if (u, x) in point_days),
                                   "by_day": {x: ({"daily_activity_alert": point_days[(u, x)][0], "alert_burst": point_days[(u, x)][1]}
                                                  if (u, x) in point_days else "no model signal") for x in md}}
    for u in honest:
        days_out["honest_employees_days_with_points"][u] = sum(1 for (uu, _) in point_days if uu == u)

    # ranking, day by day
    days = sorted(personal["day"].unique())
    first_mal = mal_events.assign(ts=pd.to_datetime(mal_events["ts_utc"], utc=True, format="ISO8601")).groupby("user")["ts"].min()
    # days with malicious OR attack-context activity (e.g. job search and USB connections leading to a theft)
    att = labels[labels["label"].isin(["malicious", "attack_context"])]
    mal_by_user_day = mal_days | set(zip(att["user"], pd.to_datetime(att["ts_utc"], utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")))
    timeline = {u: [] for u in sorted(labelled)}
    for day in days:
        for r in ranking.rank(personal[personal["day"] <= day], day, users=sorted(labelled)):
            timeline[r["user"]].append((day, r["priority"], r["score"], r["rank"]))
    rank_out = {"insiders": {}, "false_priority_days": {}}
    lo_window = pd.Timedelta(days=ranking.WINDOW_DAYS)
    for u in insiders:
        fm = first_mal[u].tz_convert(None).normalize() if u in first_mal else None
        after = [t for t in timeline[u] if fm is not None and pd.Timestamp(t[0]) >= fm]
        first = lambda lvl: next((t[0] for t in after if t[1] in lvl), None)
        rv, inv = first(("review", "investigate")), first(("investigate",))
        rank_out["insiders"][u] = {"first_malicious_day": None if fm is None else fm.strftime("%Y-%m-%d"),
                                   "first_review_or_above": rv, "first_investigate": inv,
                                   "days_to_review": None if rv is None else int((pd.Timestamp(rv) - fm).days),
                                   "days_to_investigate": None if inv is None else int((pd.Timestamp(inv) - fm).days),
                                   "priority_at_end": timeline[u][-1][1] if timeline[u] else None,
                                   "rank_at_end": timeline[u][-1][3] if timeline[u] else None}
    for u in sorted(labelled):
        clean = []
        for day, pr, sc_, rk in timeline[u]:
            dd = pd.Timestamp(day)
            has_mal = any((u, x) in mal_by_user_day for x in pd.date_range(dd - lo_window + pd.Timedelta(days=1), dd).strftime("%Y-%m-%d"))
            if not has_mal:
                clean.append(pr)
        rank_out["false_priority_days"][u] = {"days_without_attack_activity_in_window": len(clean),
                                              "review": clean.count("review"), "investigate": clean.count("investigate")}
    rank_out["final_ranking"] = [{k: r[k] for k in ("rank", "user", "score", "priority")} for r in summary["ranking"] if r["user"] in labelled]

    out = {"dataset": dataset, "through_day": through, "versions": summary.get("versions"),
           "label_counts": labels.groupby(["user", "label"]).size().unstack(fill_value=0).to_dict("index"),
           "insiders": insiders, "employees_without_malicious_label": honest,
           "events": events, "days": days_out, "ranking": rank_out,
           "note": "synthetic employees and generator labels: not a proof of real-world performance"}
    (rp / through).mkdir(parents=True, exist_ok=True)
    (rp / through / "_evaluation.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out
