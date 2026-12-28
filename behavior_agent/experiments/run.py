"""Score one timeline the way production does, under several conditions, and attach the ground truth.

Production scoring (behavior_agent/scoring.score_new) scores each closed day once, giving the model the employee's previous up to
127 tokens (one model window) as context. daily_errors() reproduces exactly that batching and keeps the reconstruction errors,
so the conditions below differ ONLY in the error scale used to turn errors into surprise:
  original   scales.npz rule (unknown employee -> module scale) = what the live pipeline does today
  personal   USER's own scale (errors.personal_scale) learnt causally from earlier closed days, with the safeguards:
             a day containing any alert (original or personal) is excluded from the baseline, and while an alert episode is
             open (consecutive days with alerts) the baseline is frozen; the first clean day after an episode only closes it.
Thresholds, quantile grids and the alert rule are the original ones in both conditions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent import artifacts, history, scoring
from behavior_agent.experiments import errors as E
from behavior_agent.preprocess import fusion


def daily_errors(events: pd.DataFrame) -> dict:
    """Errors of every token, scored day by day with the production context (max_len - 1 earlier tokens)."""
    ctx_len = artifacts.load().model_config["max_len"] - 1
    ev = scoring.stream_order(events)
    day = pd.to_datetime(ev["timestamp"]).dt.normalize()
    parts = []
    for u, idx in ev.groupby("user", sort=False).indices.items():
        idx = np.sort(idx)
        for d in sorted(day.iloc[idx].unique()):
            new = idx[(day.iloc[idx] == d).to_numpy()]
            first = int(np.searchsorted(idx, new[0])); last = int(np.searchsorted(idx, new[-1]))
            batch = ev.iloc[idx[max(0, first - ctx_len):last + 1]]
            out, ed, et, mod, timed = E.token_errors(batch)
            keep = out.set_index(["module", "event_id"]).index.isin(list(zip(ev.iloc[new]["module"], ev.iloc[new]["event_id"])))
            parts.append((out[keep].reset_index(drop=True), ed[keep], et[keep], mod[keep], timed[keep]))
    out = pd.concat([p[0] for p in parts], ignore_index=True)
    return {"out": out, "ed": np.concatenate([p[1] for p in parts]), "et": np.concatenate([p[2] for p in parts]),
            "mod": np.concatenate([p[3] for p in parts]), "timed": np.concatenate([p[4] for p in parts])}


def condition_original(err: dict) -> pd.DataFrame:
    return E.surprise_from_errors(err["out"], err["ed"], err["et"], err["mod"], err["timed"])


def condition_personal(err: dict, original: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    out = err["out"]; day = pd.to_datetime(out["timestamp"]).dt.normalize()
    res_parts, info = [], {"days": 0, "days_in_baseline": 0, "days_excluded_alert": 0, "days_frozen_after_episode": 0, "baseline_rows": []}
    for u in out["user"].unique():
        in_base = np.zeros(len(out), bool); episode_open = False
        for d in sorted(day[out["user"] == u].unique()):
            rows = np.flatnonzero(((out["user"] == u) & (day == d)).to_numpy())
            sd, st, n = E.personal_scale(err["ed"][in_base], err["et"][in_base], err["mod"][in_base], err["timed"][in_base])
            r = E.surprise_from_errors(out.iloc[rows].reset_index(drop=True), err["ed"][rows], err["et"][rows], err["mod"][rows],
                                       err["timed"][rows], personal={u: (sd, st)})
            r["baseline_tokens"] = int(in_base.sum())
            res_parts.append(r.set_index(pd.Index(rows)))
            info["days"] += 1
            if r["alert"].any() or original.iloc[rows]["alert"].any():
                episode_open = True; info["days_excluded_alert"] += 1
            elif episode_open:
                episode_open = False; info["days_frozen_after_episode"] += 1
            else:
                in_base[rows] = True; info["days_in_baseline"] += 1
        info["baseline_rows"] = np.flatnonzero(in_base).tolist()
    res = pd.concat(res_parts).sort_index()
    return res.reset_index(drop=True), info


def token_truth(built: dict, truth_events: pd.DataFrame) -> pd.DataFrame:
    """Ground truth per scored token: role of the event (1:1 modules) or of the requests in an http token."""
    role = dict(zip(truth_events["event_id"], truth_events["role"]))
    rows = []
    for m, df in built["modules"].items():
        if df is None or not len(df) or m == "volume":
            continue
        if m == "http":
            for eid, src in zip(df["event_id"], df["source_ids"]):
                rs = [role.get(i, "unknown") for i in src]
                r = "malicious" if "malicious" in rs else "attack_context" if "attack_context" in rs else "normal"
                rows.append({"module": m, "event_id": eid, "role": r, "n_events": len(rs),
                             "mixed": len(set(rs) - {"unknown"}) > 1, "n_malicious_events": rs.count("malicious")})
        else:
            for eid in df["event_id"]:
                r = role.get(eid, "unknown")
                rows.append({"module": m, "event_id": eid, "role": r, "n_events": 1, "mixed": False, "n_malicious_events": int(r == "malicious")})
    vol = built.get("volume")
    if vol is not None and len(vol):
        te = truth_events.assign(day=pd.to_datetime(truth_events["ts_utc"]).dt.tz_localize(None).dt.normalize())
        per_day = te.groupby("day")["role"].agg(lambda s: "malicious" if (s == "malicious").any() else
                                                  "attack_context" if (s == "attack_context").any() else "normal")
        for eid, ts in zip(vol["event_id"], pd.to_datetime(vol["timestamp"]).dt.normalize()):
            rows.append({"module": "volume", "event_id": eid, "role": per_day.get(ts, "normal"), "n_events": None, "mixed": False,
                         "n_malicious_events": None})
    return pd.DataFrame(rows)


def score_timeline(cert_dir: Path, truth_events: pd.DataFrame, path_adapter: str | None = None) -> dict:
    built = fusion.build_all(cert_dir, path_adapter=path_adapter)
    ev = built["events"]
    contract = fusion.contract_check(ev)
    bad = {m: v for m, v in contract.items() if v["rows"] and (v["missing"] or not v["all_finite"])}
    if bad:
        raise RuntimeError(f"model input contract violated: {bad}")
    err = daily_errors(ev)
    orig = condition_original(err)
    pers, pinfo = condition_personal(err, orig)
    fs = history.first_seen(ev)
    tt = token_truth(built, truth_events)
    out = {}
    for name, res in (("original", orig), ("personal", pers)):
        r = history.annotate(res, fs).merge(tt, on=["module", "event_id"], how="left")
        r["role"] = r["role"].fillna("unknown")
        out[name] = r
    out["personal"]["in_baseline"] = False
    out["personal"].loc[pinfo["baseline_rows"], "in_baseline"] = True
    pinfo.pop("baseline_rows")
    # http event-level view: each request inherits the score of its token
    http_events = None
    if "http" in built["modules"] and len(built["modules"]["http"]):
        h = built["modules"]["http"][["event_id", "source_ids"]].explode("source_ids").rename(columns={"source_ids": "raw_id"})
        http_events = h.merge(truth_events[["event_id", "role"]].rename(columns={"event_id": "raw_id"}), on="raw_id", how="left")
    devices = built["modules"].get("device")
    return {"scores": out, "personal_info": pinfo, "http_events": http_events, "contract": contract,
            "device_not_in_model": int((~devices["in_model"]).sum()) if devices is not None and "in_model" in devices else 0,
            "n_tokens": int(len(ev))}
