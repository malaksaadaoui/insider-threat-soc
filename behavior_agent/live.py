"""Live scoring (L1 during the day): today's events scored as they arrive, with the same frozen model and the card in force.

The nightly run (behavior_agent.pipeline run) gives the FINAL score of a day: it scores the whole closed day at once and then
updates the cards. During the day this module gives a LIVE score:
  * the events of the open day (after the last final day), each with the 127 tokens before it as context, like the final
    run, but only the events that exist now (later events of the day are not known yet);
  * the ruler of each employee is the card saved by the last nightly run (cards_in_force.npz), so nothing is learnt live;
  * the daily-activity token (volume) is NOT scored live: it counts the whole day, so it only exists at night;
  * nothing is written to the score store; the nightly run scores the day again and its scores replace the live ones.
Output: data/pipeline/<dataset>/live_scores.csv (one row per event of the open day, column status = "live").

    python -m behavior_agent.live            # one live pass now
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent import artifacts, cards, history, scoring

ROOT = artifacts.ROOT
log = logging.getLogger("behavior_agent.live")
NOT_LIVE = ("volume",)


def load_cards(csv_dir: Path) -> tuple[dict, str | None]:
    p = csv_dir / "cards_in_force.npz"
    if not p.exists():
        return {}, None
    z = np.load(p, allow_pickle=False)
    return {str(u): (z["dim"][i], z["time"][i]) for i, u in enumerate(z["users"])}, str(z["through"])


def card_users(csv_dir: Path) -> set | None:
    """Employees with a personal card in force (cards.json of the last nightly run). None = no cards file (old run)."""
    p = csv_dir / "cards.json"
    if not p.exists():
        return None
    c = json.loads(p.read_text(encoding="utf-8"))
    return {u for u, v in c.items() if cards.has_card((v or {}).get("clean_days_used"))}


def score_after(events: pd.DataFrame, after_day: str, until: pd.Timestamp | None = None, card_arrays: dict | None = None,
                first_seen: dict | None = None, with_card: set | None = None) -> pd.DataFrame:
    """Score the events of the days after `after_day` that happened before `until` (default: all), each with the
    previous tokens as context. Tokens after `until` do not exist yet. Volume tokens of those days are not scored.
    with_card: employees with a personal card; anyone else is NOT given to the model live (no personal card -> no score):
    their events come back with scored = False and no numbers."""
    sc = scoring.scorer(); ctx_len = artifacts.load().model_config["max_len"] - 1
    lo = pd.Timestamp(after_day) + pd.Timedelta(days=1)
    ts = pd.to_datetime(events["timestamp"])
    keep = (ts < until) if until is not None else pd.Series(True, index=events.index)
    keep &= ~((ts >= lo) & events["module"].isin(NOT_LIVE))
    ev = scoring.stream_order(events[keep])
    if ev.empty:
        return pd.DataFrame()
    new = (pd.to_datetime(ev["timestamp"]) >= lo).to_numpy()
    roll = history.roll_days(); classes = history.feature_classes(); first_seen = first_seen or {}
    outs = []
    for u, idx in ev.groupby("user", sort=False).indices.items():
        idx = np.sort(idx); nw = idx[new[idx]]
        if not len(nw):
            continue
        if with_card is not None and u not in with_card:
            r = ev.iloc[nw][["module", "event_id", "user", "timestamp"]].reset_index(drop=True).copy()
            r["day"] = pd.to_datetime(r["timestamp"]).dt.strftime("%Y-%m-%d")
            for c in ("surprise", "event_risk", "base_surprise"):
                r[c] = np.nan
            r["alert"] = 0; r["base_alert"] = 0; r["top_feature"] = ""; r["provisional"] = False; r["explain"] = ""
            r["card_source"] = "no personal card yet (not scored)"; r["context_tokens"] = 0; r["scored"] = False
            outs.append(r)
            continue
        first = int(np.searchsorted(idx, nw[0])); last = int(np.searchsorted(idx, nw[-1]))
        batch = ev.iloc[idx[max(0, first - ctx_len):last + 1]]
        e = sc.errors(batch)
        tok = e["tokens"].reset_index(drop=True)
        sel = tok.set_index(["module", "event_id"]).index.isin(list(zip(ev.iloc[nw]["module"], ev.iloc[nw]["event_id"])))
        mod = e["mod"][sel]; timed = e["timed"][sel]; ed = e["e_dim"][sel]; et = e["e_time"][sel]
        sd0, st0 = sc.default_scales(tok["user"].to_numpy()[sel], mod)
        base = sc.surprise(mod, timed, ed, et, sd0, st0)
        s0d, s0t = cards.start_scale(sc, u)
        cd, ct = (card_arrays or {}).get(u, (s0d, s0t))
        cd = np.asarray(cd, np.float32)[mod]; ct = np.asarray(ct, np.float32)[mod]
        res = sc.surprise(mod, timed, ed, et, cd, ct)
        r = tok[sel].reset_index(drop=True)[["module", "event_id", "user", "timestamp"]].copy()
        r["day"] = pd.to_datetime(r["timestamp"]).dt.strftime("%Y-%m-%d")
        r["surprise"] = res["surprise"].to_numpy(); r["event_risk"] = res["event_risk"].to_numpy()
        r["alert"] = res["alert"].to_numpy().astype(int); r["top_feature"] = res["top_feature"].to_numpy()
        r["base_surprise"] = base["surprise"].to_numpy(); r["base_alert"] = base["alert"].to_numpy().astype(int)
        r["card_source"] = "card of the last nightly run" if u in (card_arrays or {}) else "start scale (no card yet)"
        fs = pd.Timestamp(first_seen.get(u, r["timestamp"].min())).normalize()
        hd = (pd.to_datetime(r["timestamp"]).dt.normalize() - fs).dt.days.to_numpy()
        cls = np.array([("immediate" if f == "heure" else classes.get(m, {}).get(f, "immediate"))
                        for m, f in zip(r["module"], r["top_feature"])])
        r["provisional"] = (r["alert"].to_numpy() == 1) & (hd < roll) & np.isin(cls, ["short", "long"])
        r["explain"] = cards.explain(sc, mod, timed, ed, et, cd, ct, s0d[mod], s0t[mod])
        r["context_tokens"] = first - max(0, first - ctx_len)
        r["scored"] = True
        outs.append(r)
    outs = [o for o in outs if not o.empty and not o.isna().all().all()]     # empty parts add nothing (pandas warning)
    return pd.concat(outs, ignore_index=True) if outs else pd.DataFrame()


def live_path(dataset: str) -> Path:
    return ROOT / "data" / "pipeline" / dataset / "live_scores.csv"


def live_dir(dataset: str) -> Path:
    """Live scoring exports into its own folder, so it never touches the files the night close is reading."""
    return ROOT / "data" / "pipeline" / f"{dataset}_live"


def run_once(dataset: str = "unified", db: Path | None = None, tz: str | None = None, path_adapter: str | None = None) -> dict:
    """Export the database, build the tokens, score the open day(s) live and write live_scores.csv."""
    from data_agent.export.auto_export import get_local_timezone
    from data_agent.export.to_cert_csv import export
    from behavior_agent import pipeline
    from behavior_agent.all_events_page import details
    from behavior_agent.preprocess import fusion
    t0 = datetime.now()
    db = db or ROOT / "data" / "raw_events.db"
    path_adapter = pipeline.DEFAULT_PATH_ADAPTER if path_adapter is None else path_adapter
    out_dir = live_dir(dataset); out_dir.mkdir(parents=True, exist_ok=True)
    export(db, out_dir, tz or get_local_timezone(), dataset=dataset, labels_out=None)
    built = fusion.build_all(out_dir, path_adapter=path_adapter)
    rk = ROOT / "reports" / dataset / "_ranking.json"
    final_day = json.loads(rk.read_text(encoding="utf-8"))["through_day"] if rk.exists() else None
    if final_day is None:
        return {"status": "no final run yet: run the nightly close first"}
    card_arrays, cards_through = load_cards(ROOT / "data" / "pipeline" / dataset)
    res = score_after(built["events"], final_day, None, card_arrays, history.first_seen(built["events"]),
                      with_card=card_users(ROOT / "data" / "pipeline" / dataset))
    out = live_path(dataset)
    if len(res):
        sources = {}
        what = details(out_dir, path_adapter, sources, built=built)
        keys = list(zip(res["module"], res["event_id"].astype(str)))
        res["what"] = [what.get(k, k[0]) for k in keys]
        res["raw_ids"] = [";".join(sources.get(k) or [k[1]]) for k in keys]        # a web hour groups several raw events
        res["status"] = "live"; res["scored_at"] = datetime.now().isoformat(timespec="seconds")
        res.to_csv(out.with_suffix(".tmp"), index=False); out.with_suffix(".tmp").replace(out)
    elif out.exists():
        out.unlink()
    return {"status": "ok", "final_through_day": final_day, "cards_from_run_of": cards_through, "live_events": int(len(res)),
            "live_alerts": int(res["alert"].sum()) if len(res) else 0, "seconds": round((datetime.now() - t0).total_seconds(), 1),
            "_rows": res}                    # for the risk engine (removed before the state is saved)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified")
    a = ap.parse_args()
    r = run_once(a.dataset); r.pop("_rows", None)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
