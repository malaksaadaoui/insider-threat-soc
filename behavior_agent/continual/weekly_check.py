"""Weekly job (no training): data quality, drift of scores and features against the active version, alert / label status.

    python -m behavior_agent.continual.weekly_check --data-dir data/pipeline/unified [--as-of YYYY-MM-DD]

Week = the 7 days before --as-of (default today). Reference = the 28 days before that week.
  data quality   tokens per module and day, active users, modules that were present in the reference weeks but are missing
                 this week, share of NaN inputs and of inputs clipped at the scaler's +-8 std
  score drift    the active version's surprises this week vs its calibration (PSI over the calibration deciles), and the
                 alert rate vs the expected 1 - alert_quantile
  feature drift  per module, the shift of each scaled input's mean (in reference std units); the 5 largest are listed
  alerts/labels  alerts and user-days with alerts this week, how many of those user-days have an analyst verdict
Output: data/continual/weekly/<as_of>.json"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent.continual import data_curation, registry as R, tokens as T
from behavior_agent.continual.calibration import LEVELS
from behavior_agent.continual.config import CONTINUAL_DIR, ContinualConfig


def psi(sample: np.ndarray, qgrid: np.ndarray) -> float | None:
    if not len(sample):
        return None
    edges = np.interp(np.linspace(0, 1, 11), LEVELS, qgrid)
    edges[0], edges[-1] = -np.inf, np.inf
    obs = np.histogram(sample, edges)[0] / len(sample)
    exp = np.full(10, 0.1)
    obs = np.clip(obs, 1e-4, None)
    return float(((obs - exp) * np.log(obs / exp)).sum())


def run(data_dir: str, as_of: str, cfg: ContinualConfig, reg: R.Registry | None = None) -> dict:
    reg = reg or R.Registry()
    act = reg.active()
    if act is None:
        raise RuntimeError("no active version (run: python -m behavior_agent.continual.registry init)")
    events = T.load_events(data_dir, cfg.path_adapter)
    tab = T.token_table(events)
    tk = tab.tokens
    a = pd.Timestamp(as_of)
    w0, r0 = (a - pd.Timedelta(days=7)).strftime("%Y-%m-%d"), (a - pd.Timedelta(days=35)).strftime("%Y-%m-%d")
    week = (tk["day"] >= w0) & (tk["day"] < as_of); ref = (tk["day"] >= r0) & (tk["day"] < w0)
    mods = T.model_config()["modules"]
    # data quality
    per_day = tk[week].groupby(["day", "module"]).size().unstack(fill_value=0)
    present_ref = set(tk.loc[ref, "module"]); present_week = set(tk.loc[week, "module"])
    sc = T.model_config()["scaler"]
    nan_share, clip_share = {}, {}
    ev = events.copy(); ev["day"] = pd.to_datetime(ev["timestamp"]).dt.strftime("%Y-%m-%d")
    for m in mods:
        e = ev[(ev["module"] == m) & (ev["day"] >= w0) & (ev["day"] < as_of)]
        if len(e):
            v = e[sc[m]["features"]].to_numpy(np.float64)
            nan_share[m] = round(float(np.isnan(v).mean()), 5)
        x = tab.X[(week & (tk["module"] == m)).to_numpy()].astype(np.float32)
        if len(x):
            d = len(sc[m]["features"]); clip_share[m] = round(float((np.abs(x[:, :d]) >= 8).mean()), 5)
    quality = {"tokens_by_day_and_module": {d: {k: int(v) for k, v in r.items()} for d, r in per_day.iterrows()},
               "active_users": int(tk.loc[week, "user"].nunique()), "active_users_reference": int(tk.loc[ref, "user"].nunique()),
               "modules_missing_this_week": sorted(present_ref - present_week), "nan_input_share": nan_share,
               "clipped_input_share": clip_share}
    # score drift with the active version
    scorer = R.version_scorer(reg, act, cfg)
    rows = np.flatnonzero(week.to_numpy())
    s = scorer.score_table(tab, rows) if len(rows) else pd.DataFrame(columns=["module", "surprise", "alert", "user", "day"])
    drift = {}
    for m in mods:
        x = s.loc[s["module"] == m, "surprise"].to_numpy()
        drift[m] = {"tokens": int(len(x)), "psi_vs_calibration": psi(x, scorer.cal.qgrid[m]) if scorer.cal.n_tokens.get(m) else None,
                    "alert_rate": round(float(s.loc[s["module"] == m, "alert"].mean()), 5) if len(x) else None,
                    "expected_alert_rate": round(1 - cfg.alert_quantile, 5)}
    feat = {}
    for k, m in enumerate(mods):
        d = len(sc[m]["features"])
        xw = tab.X[(week & (tk["module"] == m)).to_numpy(), :d].astype(np.float32)
        xr = tab.X[(ref & (tk["module"] == m)).to_numpy(), :d].astype(np.float32)
        if len(xw) and len(xr) > 1:
            shift = (xw.mean(0) - xr.mean(0)) / (xr.std(0) + 1e-6)
            top = np.argsort(-np.abs(shift))[:5]
            feat[m] = [{"feature": sc[m]["features"][i], "mean_shift_in_std": round(float(shift[i]), 3)} for i in top]
    # alerts / labels
    labels = data_curation.load_labels(cfg)
    ud = s.groupby(["user", "day"])["alert"].sum() if len(s) else pd.Series(dtype=float)
    alert_days = {k for k, v in ud.items() if v > 0}
    labelled = set() if labels is None else set(zip(labels["user"], labels["day"]))
    status = {"alerts": int(s["alert"].sum()) if len(s) else 0, "user_days_with_alert": len(alert_days),
              "user_days_with_verdict": len(alert_days & labelled), "user_days_pending_review": len(alert_days - labelled),
              "analyst_label_file": labels is not None}
    out = {"as_of": as_of, "week": [w0, (a - pd.Timedelta(days=1)).strftime("%Y-%m-%d")], "reference_weeks": [r0, w0],
           "active_version": act, "data_quality": quality, "score_drift": drift, "feature_drift": feat, "alerts_and_labels": status}
    p = CONTINUAL_DIR / "weekly" / f"{as_of}.json"; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    out["path"] = str(p)
    return out


def main():
    from behavior_agent.continual import config as cf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True); ap.add_argument("--as-of", default=date.today().isoformat()); ap.add_argument("--config")
    a = ap.parse_args()
    r = run(a.data_dir, a.as_of, cf.load(a.config))
    print(json.dumps({k: r[k] for k in ("as_of", "active_version", "alerts_and_labels", "path")}, indent=2))
    print(json.dumps({"modules_missing_this_week": r["data_quality"]["modules_missing_this_week"],
                      "psi": {m: v["psi_vs_calibration"] for m, v in r["score_drift"].items()}}, indent=2))


if __name__ == "__main__":
    main()
