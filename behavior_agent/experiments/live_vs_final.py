"""Live vs final: does scoring an event during the day give the same result as scoring it at night?

At night the whole closed day is scored at once: the 127 events before the day as context, then all the day's events,
including the daily-activity (volume) event. Live, an event is scored when only the events before "now" exist, and there
is no volume event yet. This replays closed days: "final" = the nightly calculation of that day; "live" = the same
calculation cut at 12:00, 15:00 and 24:00 without the volume event. Same events, same generic ruler (the trained model's
own scale), so only the effect of the missing events is measured.
It also compares the nightly calculation with the scores in the store: those were made in larger batches (several days at
once), which moves the windows of the model; that difference shows how much a score moves with its window alone.

    python -m behavior_agent.experiments.live_vs_final [--days 20]
Output: reports/experiments/live_vs_final/REPORT.md and results.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from behavior_agent import artifacts, history, pipeline
from behavior_agent import live
from behavior_agent.preprocess import fusion

ROOT = artifacts.ROOT
CUTS = ("12:00", "15:00", "24:00")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified"); ap.add_argument("--days", type=int, default=20)
    a = ap.parse_args()
    csv_dir = ROOT / "data" / "pipeline" / a.dataset
    built = fusion.build_all(csv_dir, path_adapter=pipeline.DEFAULT_PATH_ADAPTER)
    ev = built["events"]
    final = pd.read_csv(csv_dir / "personal_scores.csv", dtype={"event_id": str},
                        usecols=["module", "event_id", "user", "day", "base_surprise", "base_alert"])
    # the busiest days, spread over time: many events and some alerts, so differences can show
    per_day = final[final["module"] != "volume"].groupby("day").agg(n=("event_id", "size"), al=("base_alert", "sum"))
    days = per_day.sort_values(["al", "n"], ascending=False).head(a.days).index.sort_values()
    fs = history.first_seen(ev); rows = []; store_cmp = []
    for d in days:
        prev = (pd.Timestamp(d) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        sub = ev[pd.to_datetime(ev["timestamp"]) < pd.Timestamp(d) + pd.Timedelta(days=1)]
        live.NOT_LIVE = ()
        nightly = live.score_after(sub, prev, None, None, fs)[["module", "event_id", "user", "base_surprise", "base_alert"]]
        live.NOT_LIVE = ("volume",)
        sm = nightly.merge(final, on=["module", "event_id", "user"], suffixes=("", "_store"))
        store_cmp.append(sm)
        for cut in CUTS:
            until = pd.Timestamp(d) + (pd.Timedelta(days=1) if cut == "24:00" else pd.Timedelta(cut + ":00"))
            r = live.score_after(sub, prev, until, None, fs)
            if r.empty:
                continue
            m = r[["module", "event_id", "user", "base_surprise", "base_alert"]].merge(nightly, on=["module", "event_id", "user"], suffixes=("_live", ""))
            m["cut"] = cut; m["day"] = d
            rows.append(m.rename(columns={"base_surprise": "surprise_final", "base_alert": "alert_final",
                                          "base_surprise_live": "surprise_live", "base_alert_live": "alert_live"}))
        print(d, "done", flush=True)
    st = pd.concat(store_cmp, ignore_index=True)
    st_line = (f"Nightly calculation vs stored scores (made in larger batches): {len(st)} events, same alert decision for "
               f"{int((st['base_alert'] == st['base_alert_store']).sum())}, surprise difference > 0.01 for "
               f"{int(((st['base_surprise'] - st['base_surprise_store']).abs() > 0.01).sum())}, largest "
               f"{(st['base_surprise'] - st['base_surprise_store']).abs().max():.3f}.")
    res = pd.concat(rows, ignore_index=True)
    res["diff"] = (res["surprise_live"] - res["surprise_final"]).abs()
    out = ROOT / "reports" / "experiments" / "live_vs_final"; out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "results.csv", index=False)
    lines = ["# Live vs final scores", "",
             f"Days replayed: {len(days)} (the days with the most model alerts). Ruler: the trained model's own (generic) scale.", "",
             "| cut | events | same alert decision | live alert, final not | final alert, live not | largest surprise difference | events with difference > 0.01 |",
             "|---|---|---|---|---|---|---|"]
    summ = {"store_vs_nightly": st_line}
    for cut, g in res.groupby("cut"):
        same = int((g["alert_live"] == g["alert_final"]).sum())
        lf = int(((g["alert_live"] == 1) & (g["alert_final"] == 0)).sum()); fl = int(((g["alert_live"] == 0) & (g["alert_final"] == 1)).sum())
        big = int((g["diff"] > 0.01).sum())
        summ[cut] = {"events": len(g), "same": same, "live_only": lf, "final_only": fl, "max_diff": round(float(g["diff"].max()), 4), "diff_gt_0.01": big}
        lines.append(f"| {cut} | {len(g)} | {same} | {lf} | {fl} | {g['diff'].max():.4f} | {big} |")
    lines += ["", st_line, "", "Reading: the 24:00 row has all the events of the day but no volume event (its only difference with the night).",
              "The 12:00 and 15:00 rows show what changes when the later events of the day do not exist yet.", ""]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
