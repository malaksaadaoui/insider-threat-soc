"""Weekly health check: is the data arriving, and are the scores drifting? (No learning, no alerts on people.)

    python -m behavior_agent.health [--dataset unified] [--through-day YYYY-MM-DD]

Reads what the daily run wrote (CSVs, personal_scores.csv) and the collectors' heartbeats (raw_events.db) and reports:
  sources     per employee and source: events in the last 7 days vs the weekly average of the 4 weeks before.
              'stopped' = had data before, none this week; 'not collected' = never any data. A stopped source means the
              model and the cards are blind to that activity (absence of logs is not normal behaviour).
  collectors  last heartbeat of each machine and its counters (e.g. logon events skipped as non-interactive)
  drift       per source, over the employees active in both periods: mean surprise (personal card) of the last 7 days /
              the 4 weeks before, and the same for the share of firm alerts. A ratio far from 1 for everyone at once points to a data or collector change (new
              software, a broken collector, a time-zone problem), not to an insider; the monthly adapter (Phase 4) is the
              intended answer to a lasting company-wide change.
Writes reports/<dataset>/_health.json and returns the same dictionary."""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone

import pandas as pd

from behavior_agent import artifacts

SOURCES = {"logon": "authentication", "email": "email", "device": "device", "file": "file", "http": "http"}
DRIFT_LIMITS = (0.67, 1.5)
REGULAR_PER_WEEK = 3          # a source is 'stopped' only if it usually sends at least this many events a week (USB use is occasional)


def _events(d):
    rows = []
    for name in SOURCES:
        p = d / f"{name}.csv"
        if p.exists():
            df = pd.read_csv(p, dtype=str, keep_default_na=False, usecols=["user", "date"])
            if len(df):
                df["ts"] = pd.to_datetime(df["date"], format="%m/%d/%Y %H:%M:%S", errors="coerce"); df["source"] = name
                rows.append(df[["user", "ts", "source"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["user", "ts", "source"])


def check(dataset: str = "unified", through_day: str | None = None, db=None) -> dict:
    d = artifacts.ROOT / "data" / "pipeline" / dataset
    end = pd.Timestamp(through_day) if through_day else pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    wk0, wk_prev = end - pd.Timedelta(days=6), end - pd.Timedelta(days=34)
    ev = _events(d); ev["user"] = ev["user"].str.upper()
    sources = {}
    for u in sorted(ev["user"].unique()):
        g = ev[ev["user"] == u]; sources[u] = {}
        for s in SOURCES:
            x = g[g["source"] == s]["ts"].dt.normalize()
            last7 = int(((x >= wk0) & (x <= end)).sum()); prev = ((x >= wk_prev) & (x < wk0)).sum() / 4.0
            status = ("not collected" if not len(x) else "stopped" if (last7 == 0 and prev >= REGULAR_PER_WEEK)
                      else "ok" if last7 else "idle")
            sources[u][s] = {"status": status, "last_7_days": last7, "previous_weekly_average": round(float(prev), 1),
                             "last_event": None if not len(x) else str(g[g["source"] == s]["ts"].max())}
    problems = [f"{u}: {s} {v['status']}" for u, ss in sources.items() for s, v in ss.items() if v["status"] in ("stopped", "not collected")]

    drift = {}
    ps = d / "personal_scores.csv"
    if ps.exists():
        p = pd.read_csv(ps, usecols=["user", "module", "day", "surprise", "alert", "provisional"])
        p["day"] = pd.to_datetime(p["day"]); p["firm"] = (p["alert"] == 1) & ~(p["provisional"].astype(str).str.lower() == "true")
        for m, g in p.groupby("module"):
            a, b = g[(g["day"] >= wk0) & (g["day"] <= end)], g[(g["day"] >= wk_prev) & (g["day"] < wk0)]
            both = set(a["user"]) & set(b["user"])            # same employees in both periods: no change of population mix
            a, b = a[a["user"].isin(both)], b[b["user"].isin(both)]
            if len(a) and len(b):
                r = float(a["surprise"].mean() / b["surprise"].mean()) if b["surprise"].mean() else None
                drift[m] = {"employees_compared": len(both), "tokens_last_7_days": int(len(a)), "tokens_previous_4_weeks": int(len(b)),
                            "mean_surprise_ratio": None if r is None else round(r, 3),
                            "firm_alert_share_last_7_days": round(float(a["firm"].mean()), 4),
                            "firm_alert_share_previous_4_weeks": round(float(b["firm"].mean()), 4),
                            "drifting": bool(r is not None and not (DRIFT_LIMITS[0] <= r <= DRIFT_LIMITS[1]))}
    problems += [f"score drift on {m}: mean surprise x{v['mean_surprise_ratio']}" for m, v in drift.items() if v["drifting"]]

    collectors = {}
    dbp = db or artifacts.ROOT / "data" / "raw_events.db"
    if dbp.exists():
        con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        try:
            for host, t, body in con.execute("SELECT host, MAX(received_at), body FROM heartbeats GROUP BY host"):
                b = json.loads(body) if body else {}
                age_h = (datetime.now(timezone.utc).timestamp() - float(t)) / 3600
                collectors[host] = {"last_heartbeat": datetime.fromtimestamp(float(t)).isoformat(timespec="seconds"),
                                    "hours_ago": round(age_h, 1), "counters": b.get("counters", {}), "last_event_age_s": b.get("last_event_age_s", {})}
                if age_h > 24:
                    problems.append(f"collectors on {host}: no heartbeat for {age_h:.0f} h (agents not running?)")
                c = b.get("counters", {})
                if c.get("logon.collected", 0) == 0 and any(k.startswith("logon.skipped") for k in c):
                    problems.append(f"collectors on {host}: logon events seen but none kept "
                                    f"({', '.join(f'{k}={v}' for k, v in c.items() if k.startswith('logon.skipped'))}); lock and unlock the PC to test")
        except sqlite3.OperationalError:
            pass
        finally:
            con.close()
    out = {"dataset": dataset, "through_day": end.strftime("%Y-%m-%d"), "generated_at": datetime.now().isoformat(timespec="seconds"),
           "window": {"this_week": [wk0.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")],
                      "baseline": [wk_prev.strftime("%Y-%m-%d"), (wk0 - pd.Timedelta(days=1)).strftime("%Y-%m-%d")]},
           "status": "ok" if not problems else "attention", "problems": problems,
           "sources": sources, "drift": drift, "collectors": collectors}
    rp = artifacts.ROOT / "reports" / dataset; rp.mkdir(parents=True, exist_ok=True)
    (rp / "_health.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified"); ap.add_argument("--through-day")
    a = ap.parse_args()
    h = check(a.dataset, a.through_day)
    print(json.dumps({k: h[k] for k in ("through_day", "status", "problems", "drift")}, indent=2))


if __name__ == "__main__":
    main()
