"""Behavior Agent score: behaviour OVER TIME, per employee and per suspicious period, next to the model's event scores.

The model (model.pt) scores single events: it sees SUDDEN anomalies. A slow insider who adds a little more each week
may never produce one very rare event. This score looks at the same model evidence over days and weeks:

  behaviour days   only days scored with the employee's OWN personal card, and only evidence scored with it (no personal
                   card means no score, behavior_agent/cards.py: a new employee's alert storm is not behaviour over time)
  daily evidence   e(u, d) = sum over the day's red events of contribution x reliability (behavior_agent/risk/calibrate.py:
                   the same units as the risk engine; normal events add 0)
  cumulative drift one-sided CUSUM against the employee's OWN baseline (their active days in [d-60, d-14], the window and
                   quarantine of the personal cards, behavior_agent/cards.py): D(d) = max(0, D(d-1) + e(d) - (mean + 0.5 sd)).
                   (k = 0.5 sd, h = 4 sd: the textbook CUSUM pair, tuned for a lasting shift of one standard deviation;
                   not chosen on any label). sd is never below the population's day-to-day sd in the same window, so one
                   stray red event of a quiet person is not a lasting change. No own baseline day yet -> the population's.
                   D is held at the alarm line once it reaches it (D <= h): what matters after the alarm is whether the
                   behaviour goes on, not how far above the line it went. Without that, a two-week attack would keep D
                   high for months after it stopped (D only drains by k a day) and a period would never close.
  suspicious period an excursion of D that reaches the alarm line h: from the change point (the last day D was 0) to the
                   day D comes back to 0, i.e. at most h/k = 8 quiet days (of one sd) after the behaviour stops.
                   Behavior flag = D >= h (the CUSUM alarm): on while every day stays above mean + k. Excursions that
                   never reach h are ordinary ups and downs, not periods.
  components       of the period up to day d (all causal: day d only sees days <= d)
                     duration       calendar days since the period started
                     drift          D(d)
                     stages         scenario stages reached IN ORDER (access -> preparation -> collection ->
                                    exfiltration): most distinct stages on one time-ordered chain of the period's red events
                     sources        distinct sources with red evidence in the period (cross-module evidence)
  score 0-100      reference = every employee's days in [d-60, d-14] (same window and quarantine: an ongoing change is
                   not part of its own yardstick). Each component -> its empirical tail probability among the reference;
                   Fisher's method combines them; the combined statistic is reported as its percentile among the
                   reference days (computed the same way, which also corrects for the components not being independent).
                   99 = stronger behaviour-over-time evidence than 99 % of the reference days. No reference day yet =
                   not scored. It is NOT a probability of an attack (the Decision Agent calibrates that).

Model score (sudden anomalies), on the same scale: the day's single strongest red event (contribution x reliability),
as its percentile among the reference days. Model flag = condition A of the risk policy (one very rare, reliable event,
behavior_agent/risk/policy.py): the model's own line for a sudden anomaly.

Stages are assigned only to events the MODEL already flagged (red), from observed facts (source, what happened, the
model's most unusual input). They describe evidence; they never create any.

Stored in risk.db next to the model's event scores: ba_daily (one row per employee-day), ba_periods, and ba_reports
(the Behavior Agent report of a new or materially changed period: the trigger of the Decision Agent).
    python -m behavior_agent.behavior_score            # recompute and store, print the open periods"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd

from behavior_agent import cards
from behavior_agent.risk import engine, policy as rpolicy, store

log = logging.getLogger("behavior_agent.behavior_score")
VERSION = "behavior_score_v1"
POLICY = {"version": VERSION, "baseline_window_days": cards.WINDOW_DAYS, "baseline_quarantine_days": cards.QUARANTINE_DAYS,
          "cusum_reference_sd": 0.5, "cusum_alarm_sd": 4.0}
STAGES = ("access", "preparation", "collection", "exfiltration")
STAGE_TEXT = {"access": "unusual access (logon time, PC, session)",
              "preparation": "preparation (USB key connected; job, cloud, hacking or download sites)",
              "collection": "collection (files opened or read from USB; data gathered or moved inside the company)",
              "exfiltration": "exfiltration (data leaving: copy to USB, web upload, mail to an outside address)"}
COMPONENTS = ("duration", "drift", "stages", "sources")
VOL_PREFIX = (("authentication", "authentication"), ("email", "email"), ("device", "device"), ("file", "file"), ("http", "http"))


# ------------------------------------------------------------------------------------------------ stages (facts only)
def stage_of(module: str, what: str, top: str) -> str:
    """Stage of one RED event, from what was observed. Exfiltration means data LEAVING the company (copied to USB,
    uploaded, mailed to an outside address); a large or BCC mail between colleagues moves data inside the company
    (collection); a USB key connected opens a channel (preparation)."""
    w, t = str(what or "").lower(), str(top or "").lower()
    if module == "volume":                          # the model's daily summary: its most unusual count says what grew
        if any(k in t for k in ("to_removable", "upload", "external")):
            return "exfiltration"
        if "from_removable" in t or t.startswith("file") or any(k in t for k in ("bcc", "attachment", "large")):
            return "collection"
        if t.startswith("http") or t.startswith("device"):
            return "preparation"
        return "access"
    if module == "authentication":
        return "access"
    if module == "device":
        return "preparation"
    if module == "file":
        return "exfiltration" if "to usb" in w else "collection"
    if module == "email":
        if not w.startswith("send"):
            return "collection"
        if "[external" in w:
            return "exfiltration"
        return "collection" if any(k in w for k in ("attachment", "bcc", "large")) or "bcc" in t or "large" in t else "access"
    if module == "http":
        if "upload" in t or "upload" in w:
            return "exfiltration"
        return "preparation"
    return "access"


def source_of(module: str, top: str) -> str:
    if module != "volume":
        return module
    t = str(top or "")
    return next((m for p, m in VOL_PREFIX if t.startswith(p)), "volume")


def distinct_ordered_stages(seq: list[int]) -> int:
    """Distinct stages on the best ordered chain: the most stages an analyst can read in order."""
    best = 0
    reach = [0] * len(STAGES)                                  # reach[s] = most distinct stages of a chain ending at stage s
    for x in seq:
        reach[x] = max(reach[x], 1 + max([reach[s] for s in range(x)], default=0))
        best = max(best, reach[x])
    return best


# ------------------------------------------------------------------------------------------------ computation
PERSONAL = ("personal", "card of the last nightly run")


def _evidence(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(red evidence rows, active days) from risk.db scored_events (final + live, deduplicated by the risk engine).
    No personal card means no score (behavior_agent/cards.py): only days on which the employee was scored with their OWN card
    are behaviour days, and only evidence scored with their own card counts. The alert storm of a new employee compared
    with an unknown starting scale is not behaviour over time."""
    q = ",".join("?" * len(PERSONAL))
    ev = pd.read_sql("SELECT module, event_id, user, ts, t, day, status, contribution, reliability, top_feature, what, keys "
                     f"FROM scored_events WHERE contribution > 0 AND status <> 'live, not in final' AND card_source IN ({q})",
                     con, params=PERSONAL)
    days = pd.read_sql("SELECT user, day, COUNT(*) AS events FROM scored_events WHERE status <> 'live, not in final' "
                       f"AND card_source IN ({q}) GROUP BY user, day", con, params=PERSONAL)
    if len(ev):
        ev["w"] = ev["contribution"] * ev["reliability"]
        ev["stage"] = [stage_of(m, w, t) for m, w, t in zip(ev["module"], ev["what"], ev["top_feature"])]
        ev["source"] = [source_of(m, t) for m, t in zip(ev["module"], ev["top_feature"])]
    return ev, days


def _tail(ref_sorted: np.ndarray, v: float) -> float:
    """Empirical P(X >= v) among the reference values, with +1 smoothing (never 0)."""
    n = len(ref_sorted)
    ge = n - np.searchsorted(ref_sorted, v, side="left")
    return (1.0 + ge) / (1.0 + n)


def _pct(ref_sorted: np.ndarray, v: float) -> float:
    """Percentile 0-100 of v among the reference: share of reference values strictly below v (ties do not count)."""
    n = len(ref_sorted)
    return 0.0 if n == 0 else 100.0 * np.searchsorted(ref_sorted, v, side="left") / n


def compute(ev: pd.DataFrame, days: pd.DataFrame, pol: dict | None = None, risk_pol: dict | None = None) -> pd.DataFrame:
    """One row per (user, active day), causal. Pure function (no file)."""
    pol = pol or POLICY
    risk_pol = risk_pol or rpolicy.DEFAULTS
    tr = risk_pol["trigger"]
    cols = ["user", "day", "evidence", "base_mean", "base_sd", "baseline", "drift", "period_id", "duration", "stages",
            "stage_list", "sources", "source_list", "model_peak", "model_flag", "ba_stat", "ba_score", "model_score", "ba_flag",
            "ba_line"]
    if days is None or not len(days):
        return pd.DataFrame(columns=cols)
    ev = ev if ev is not None and len(ev) else pd.DataFrame(columns=["user", "day", "w", "stage", "source", "t", "reliability"])
    mass = ev.groupby(["user", "day"])["w"].sum() if len(ev) else pd.Series(dtype=float)
    peak = ev.groupby(["user", "day"])["w"].max() if len(ev) else pd.Series(dtype=float)
    crit = ev[(ev["w"] >= tr["critical"]) & (ev["reliability"] >= tr["critical_min_reliability"])] if len(ev) else ev
    a_days = set(zip(crit["user"], crit["day"])) if len(crit) else set()
    grid = days[["user", "day"]].drop_duplicates().sort_values(["day", "user"]).reset_index(drop=True)
    grid["evidence"] = [float(mass.get((u, d), 0.0)) for u, d in zip(grid["user"], grid["day"])]
    grid["model_peak"] = [float(peak.get((u, d), 0.0)) for u, d in zip(grid["user"], grid["day"])]
    grid["model_flag"] = [(u, d) in a_days for u, d in zip(grid["user"], grid["day"])]
    grid["dt"] = pd.to_datetime(grid["day"])
    W, Q, K, H = int(pol["baseline_window_days"]), int(pol["baseline_quarantine_days"]), pol["cusum_reference_sd"], pol["cusum_alarm_sd"]
    wlo, whi = pd.Timedelta(days=W), pd.Timedelta(days=Q)

    # per user: baseline, CUSUM, excursions, components (causal)
    stage_idx = {s: i for i, s in enumerate(STAGES)}
    ev_by_user = {u: g.sort_values("t") for u, g in ev.groupby("user")} if len(ev) else {}
    rows = []
    for u, g in grid.groupby("user", sort=True):
        g = g.sort_values("dt")
        D, pid, start = 0.0, None, None
        ue = ev_by_user.get(u)
        for r in g.itertuples():
            lo, hi = pd.Timestamp(r.dt) - wlo, pd.Timestamp(r.dt) - whi
            window = grid[(grid["dt"] >= lo) & (grid["dt"] <= hi)]
            own = window[window["user"] == u]["evidence"]
            pop = window["evidence"]
            base, kind = (own, "own") if len(own) else (pop, "population" if len(pop) else "none")
            mu = float(base.mean()) if len(base) else 0.0
            # never stricter than the population's own day-to-day variation: one stray red event of a quiet person is
            # not a lasting change
            sd = max(float(base.std(ddof=0)) if len(base) > 1 else 0.0, float(pop.std(ddof=0)) if len(pop) > 1 else 0.0)
            D = min(max(0.0, D + r.evidence - (mu + K * sd)), H * sd) if kind != "none" else 0.0     # held at the line h
            if D > 0 and pid is None:
                start = r.day; pid = f"PER-{u}-{start}"           # change point estimate: the last day the drift was 0
            stage_list, source_list, dur, st, so = [], [], 0, 0, 0
            if D > 0:
                dur = (r.dt - pd.Timestamp(start)).days + 1
                if ue is not None:
                    pe = ue[(ue["day"] >= start) & (ue["day"] <= r.day)]
                    seq = [stage_idx[s] for s in pe["stage"]]
                    st = distinct_ordered_stages(seq)
                    stage_list = [s for s in STAGES if s in set(pe["stage"])]
                    source_list = sorted(set(pe["source"]) - {"volume"})
                    so = len(source_list)
            rows.append({"user": u, "day": r.day, "evidence": round(r.evidence, 4), "base_mean": round(mu, 4), "base_sd": round(sd, 4),
                         "baseline": kind, "drift": round(D, 4), "period_id": pid if D > 0 else None, "duration": dur,
                         "stages": st, "stage_list": stage_list, "sources": so, "source_list": source_list,
                         "model_peak": round(r.model_peak, 4), "model_flag": bool(r.model_flag),
                         "ba_line": round(H * sd, 4), "ba_flag": bool(kind != "none" and sd > 0 and D >= H * sd)})
            if D == 0:
                pid, start = None, None
    out = pd.DataFrame(rows).sort_values(["day", "user"]).reset_index(drop=True)
    # a suspicious period is an excursion of the drift that reached the alarm line; the others were ordinary ups and
    # downs and are not periods (their days keep their causal score, without a period)
    alarmed = set(out.loc[out["ba_flag"], "period_id"].dropna())
    out["period_id"] = [p if p in alarmed else None for p in out["period_id"]]
    return _score(out, W, Q)


def _fisher(comp: np.ndarray, refs: list[np.ndarray]) -> np.ndarray:
    """Fisher statistic -2 sum ln p of each row, p = empirical tail of each component among the reference (0 if no evidence)."""
    out = np.zeros(len(comp))
    for i, row in enumerate(comp):
        if row.max() > 0:
            out[i] = -2.0 * sum(np.log(_tail(refs[j], v)) for j, v in enumerate(row) if v > 0)
    return out


def _score(out: pd.DataFrame, W: int, Q: int) -> pd.DataFrame:
    """Scores of day d against the reference = every employee's days in [d-W, d-Q] (the card window and quarantine: an
    ongoing change is not part of its own yardstick). No reference day yet -> not scored (NaN)."""
    comp = out[list(COMPONENTS)].to_numpy(dtype=float)
    dts = pd.to_datetime(out["day"]).to_numpy()
    peak = out["model_peak"].to_numpy(dtype=float)
    n = len(out)
    stat = np.zeros(n); ba = np.full(n, np.nan); ms = np.full(n, np.nan); nref = np.zeros(n, dtype=int)
    for d in np.unique(dts):
        idx = np.flatnonzero(dts == d)
        ref = np.flatnonzero((dts >= d - np.timedelta64(W, "D")) & (dts <= d - np.timedelta64(Q, "D")))
        nref[idx] = len(ref)
        if not len(ref):
            continue
        refs = [np.sort(comp[ref, j]) for j in range(len(COMPONENTS))]
        today = _fisher(comp[idx], refs)
        stat[idx] = today
        sref = np.sort(_fisher(comp[ref], refs))                 # the reference days, on the same yardstick
        mref = np.sort(peak[ref])
        for k, i in enumerate(idx):
            ba[i] = _pct(sref, today[k]) if today[k] > 0 else 0.0
            ms[i] = _pct(mref, peak[i]) if peak[i] > 0 else 0.0
    out["ba_stat"] = np.round(stat, 4)
    out["ba_score"] = np.round(ba, 1)
    out["model_score"] = np.round(ms, 1)
    out["reference_days"] = nref
    return out


def periods(daily: pd.DataFrame, ev: pd.DataFrame, incidents: list[dict] | None = None, through: str | None = None) -> list[dict]:
    """One record per suspicious period (what the Decision Agent reads)."""
    out = []
    if daily is None or not len(daily):
        return out
    last_day = through or daily["day"].max()
    user_last = daily.groupby("user")["day"].max().to_dict()
    for pid, g in daily[daily["period_id"].notna()].groupby("period_id"):
        g = g.sort_values("day")
        u = g["user"].iloc[0]; start, end = g["day"].iloc[0], g["day"].iloc[-1]
        last = g.iloc[-1]
        pe = ev[(ev["user"] == u) & (ev["day"] >= start) & (ev["day"] <= end)].sort_values("t") if len(ev) else ev
        stage_first = {}
        for s, ts in zip(pe["stage"], pe["ts"]) if len(pe) else []:
            stage_first.setdefault(s, ts)
        top = pe.sort_values("w", ascending=False).head(12).sort_values("t") if len(pe) else pe
        inc = [i for i in (incidents or []) if i["user"] == u and i["opened_at"][:10] <= end
               and (i["last_evidence_at"] or i["opened_at"])[:10] >= start]
        open_ = end == user_last.get(u) and last["drift"] > 0
        flags_b = g[g["ba_flag"]]["day"].tolist(); flags_m = g[g["model_flag"]]["day"].tolist()
        out.append({
            "period_id": pid, "user": u, "start": start, "end": end, "open": bool(open_),
            "days": int((pd.Timestamp(end) - pd.Timestamp(start)).days + 1), "active_days": int(len(g)),
            "evidence_days": int((g["evidence"] > 0).sum()),
            "ba_score_now": float(last["ba_score"]), "ba_score_peak": float(g["ba_score"].max()),
            "model_score_peak": float(g["model_score"].max()), "drift_now": float(last["drift"]), "drift_peak": float(g["drift"].max()),
            "ba_stat_peak": float(g["ba_stat"].max()), "model_peak_weight": float(g["model_peak"].max()),
            "stages_in_order": int(last["stages"]), "stages": [{"stage": s, "first_seen": stage_first[s], "what": STAGE_TEXT[s],
                                                                   "evidence": int((pe["stage"] == s).sum())} for s in STAGES if s in stage_first],
            "sources": list(last["source_list"]), "baseline": str(last["baseline"]),
            "ba_flag_days": flags_b, "model_flag_days": flags_m,
            "first_ba_flag": flags_b[0] if flags_b else None, "first_model_flag": flags_m[0] if flags_m else None,
            "personal_card_share": round(float((pe["reliability"] >= 1.0).mean()), 3) if len(pe) else 0.0,
            "last_evidence_at": str(pe["ts"].max()) if len(pe) else None,
            "evidence": [{"module": r.module, "event_id": str(r.event_id), "at": r.ts, "source": r.source, "what": r.what,
                          "top_feature": r.top_feature, "stage": r.stage, "weight": round(float(r.w), 3),
                          "reliability": round(float(r.reliability), 2)} for r in top.itertuples()],
            "evidence_count": int(len(pe)),
            "incidents": [i["id"] for i in inc],
            "through_day": last_day,
        })
    return out


# ------------------------------------------------------------------------------------------------ storage + reports
def _material(p: dict) -> dict:
    """What makes a new Behavior Agent report: the facts an analyst would read differently."""
    return {k: p[k] for k in ("period_id", "end", "open", "stages_in_order", "sources", "first_ba_flag", "first_model_flag", "incidents")} | \
        {"ba_score_now": round(p["ba_score_now"]), "stages": [s["stage"] for s in p["stages"]]}


def update(dataset: str = "unified", db=None) -> dict:
    """Recompute from risk.db, store ba_daily / ba_periods, and write a report for every new or materially changed period."""
    path = db or store.path(dataset)
    if not path.exists():
        return {"days": 0, "periods": 0, "reports": 0}
    with engine.LOCK:
        con = store.connect(path)
        try:
            ev, days = _evidence(con)
            daily = compute(ev, days, POLICY, rpolicy.load(dataset))
            incs = [dict(r) for r in con.execute("SELECT id, user, status, opened_at, last_evidence_at FROM incidents")]
            pers = periods(daily, ev, incs)
            wall = datetime.now().isoformat(timespec="seconds")
            con.execute("BEGIN")
            con.execute("DELETE FROM ba_daily")
            con.executemany("INSERT INTO ba_daily VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
                (r.user, r.day, r.evidence, r.base_mean, r.base_sd, r.baseline, r.drift, r.period_id, int(r.duration), int(r.stages),
                 json.dumps(r.stage_list), int(r.sources), json.dumps(r.source_list), r.model_peak, r.model_score, int(r.model_flag),
                 r.ba_stat, r.ba_score, int(r.ba_flag), None if not np.isfinite(r.ba_line) else float(r.ba_line), wall)
                for r in daily.itertuples()])
            con.execute("DELETE FROM ba_periods")
            con.executemany("INSERT INTO ba_periods VALUES(?,?,?,?,?,?,?,?,?)", [
                (p["period_id"], p["user"], p["start"], p["end"], int(p["open"]), p["ba_score_peak"], p["ba_score_now"],
                 json.dumps(p, default=str), wall) for p in pers])
            n_rep, reported = 0, set()
            for p in pers:
                h = hashlib.sha256(json.dumps(_material(p), sort_keys=True, default=str).encode()).hexdigest()[:16]
                last = con.execute("SELECT hash FROM ba_reports WHERE period_id=? ORDER BY written DESC, rowid DESC LIMIT 1",
                                   (p["period_id"],)).fetchone()
                if last and last["hash"] == h:
                    continue
                rev = con.execute("SELECT COUNT(*) FROM ba_reports WHERE period_id=?", (p["period_id"],)).fetchone()[0] + 1
                rid = f"BAR-{p['period_id'][4:]}-{rev}"
                con.execute("INSERT INTO ba_reports(report_id, period_id, user, written, hash, body) VALUES(?,?,?,?,?,?)",
                            (rid, p["period_id"], p["user"], wall, h, json.dumps({"report_id": rid, "dataset": dataset, "version": VERSION,
                                                                                   "written": wall, **p}, default=str)))
                n_rep += 1; reported.add(p["period_id"])
            linked = link_periods(con, pers, reported, rpolicy.load(dataset))
            store.set_meta(con, "behavior_score", {"wall": wall, "version": VERSION, "days": len(daily), "periods": len(pers), "reports": n_rep,
                                                    **linked})
            con.execute("COMMIT")
        except Exception:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()
    return {"days": int(len(daily)), "periods": len(pers), "open_periods": sum(p["open"] for p in pers), "reports": n_rep, **linked}


def link_periods(con, pers: list[dict], reported: set, pol: dict) -> dict:
    """Trigger D. Every OPEN suspicious period belongs to the employee's case:
      * the employee has an open incident -> the newest one is tagged with the period (the case is 'sustained');
      * no open incident -> an incident opens with the period's evidence (condition D), and the AI investigates it.
    A period whose incident the administrator already closed opens a new one only when the period changed materially
    (a new Behavior Agent report in this update): a closed case does not come back unchanged."""
    from behavior_agent.risk import incidents
    opened, tagged = [], []
    for p in pers:
        if not p["open"]:
            continue
        u, pid = p["user"], p["period_id"]
        open_inc = incidents.open_incidents(con, u)
        if open_inc:
            if not any(i["period_id"] == pid for i in open_inc):
                iid = open_inc[-1]["id"]
                con.execute("UPDATE incidents SET period_id=?, updated_wall=? WHERE id=?", (pid, incidents.wall(), iid))
                tagged.append(iid)
            continue
        seen = con.execute("SELECT 1 FROM incidents WHERE period_id=? LIMIT 1", (pid,)).fetchone()
        if seen and pid not in reported:
            continue
        rows = [con.execute("SELECT * FROM scored_events WHERE module=? AND event_id=?", (e["module"], e["event_id"])).fetchone()
                for e in p["evidence"]]
        a = engine.snapshot(con, u, pol)
        opened.append(incidents.create_sustained(con, p, a, [r for r in rows if r is not None]))
    if opened or tagged:
        log.info("trigger D: %d incident(s) opened, %d tagged with their suspicious period", len(opened), len(tagged))
    return {"sustained_opened": opened, "sustained_tagged": tagged}


def update_safely(dataset: str = "unified") -> dict:
    """After every risk-engine update (live pass, night close): recompute the Behavior Agent score. Every new or
    materially changed period writes a report (ba_reports), kept for a Decision Agent (removed for now).
    Never raises: a failure is returned (and logged) so scoring keeps running."""
    try:
        return {"behavior": update(dataset)}
    except Exception as e:
        log.exception("behavior score failed")
        return {"behavior": {"error": str(e)[:300]}}


def read_daily(con, user: str | None = None) -> pd.DataFrame:
    q = "SELECT * FROM ba_daily" + (" WHERE user=?" if user else "") + " ORDER BY day, user"
    return pd.read_sql(q, con, params=(user,) if user else None)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified")
    a = ap.parse_args()
    print(json.dumps(update(a.dataset), indent=1, default=str))


if __name__ == "__main__":
    main()
