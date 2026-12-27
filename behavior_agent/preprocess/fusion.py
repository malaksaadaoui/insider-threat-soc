"""Module outputs -> the event table BehaviorScorer.score() expects, reproducing the fusion notebook (`fusion-mel-sequences.ipynb`):
  cell 7  add_module: drop time-of-day / day-of-week columns (the model gets time from its own 8 time features)
  cell 9  drop fixed-hour rules (after_hours, ...); replace authentication/email history counters by n_prev30d_log1p
  cell 11 one "volume of the day" token per (user, active day)
The fusion scaler (cell 13) is applied inside BehaviorScorer from config.json."""
from __future__ import annotations

import importlib.util
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from behavior_agent import artifacts
from behavior_agent.preprocess import authentication, device, email, file, http

TIME_COL = re.compile(r"(^|_)(minute|hour|dow)_(sin|cos)(_scaled)?$|^is_weekend$")
STATIC_RX = r"after_hours|off_hours|outside_hours"
COUNTER_RX = r"(^|_)(events_so_far|user_history|history)(_|$)"
COUNTER_MODULES = ["authentication", "email"]
ROLL_DAYS = 30
MODULES = ["authentication", "email", "device", "file", "http"]
ID_COLS = ["module", "event_id", "user", "timestamp"]


@lru_cache(maxsize=1)
def inference_module():
    """The model package's own inference.py (BehaviorScorer, volume_tokens), imported unchanged."""
    spec = importlib.util.spec_from_file_location("cyberia_inference", artifacts.MODEL_DIR / "inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norm_user(u):
    return pd.Series(np.asarray(u)).astype(str).str.strip().str.split("/").str[-1].str.upper().to_numpy()


def prev_window_count(user, ts, days):
    """cell 9, unchanged: events of the same user in the `days` days before (the event itself excluded)."""
    o = np.lexsort((ts, user)); u_, t_ = np.asarray(user)[o], np.asarray(ts, np.int64)[o]
    uc = np.cumsum(np.r_[True, u_[1:] != u_[:-1]]).astype(np.int64) - 1; key = uc * 10**10 + t_
    c = np.arange(len(t_)) - np.searchsorted(key, key - days * 86400, side="left"); out = np.empty(len(t_), np.float32); out[o] = c; return out


def npz_features(module: str, df: pd.DataFrame) -> list[str]:
    """Column order of each module's model-data export (what the fusion notebook loaded)."""
    if module == "authentication":
        return [f"{c}_scaled" if c in authentication.EVENT_SCALE_COLS else c for c in authentication.EVENT_FEATURES]
    if module == "email":
        return list(email.SCALED_NAMES)
    if module == "device":
        return device.NUMERIC_FEATURES + ["is_connect"]
    if module == "file":
        nums = [c["name"] for c in artifacts.load().file_config["numeric_features"]]
        return nums + [c for c in df.columns if re.match(r"^(act|ext|shape)_\d+$", c)]
    if module == "http":
        start = list(df.columns).index("n_log1p")
        return list(df.columns[start:])
    raise ValueError(module)


def to_model_frame(module: str, df: pd.DataFrame) -> pd.DataFrame:
    """One module -> ID_COLS + model feature columns (cells 7 and 9)."""
    if df is None or df.empty:
        return pd.DataFrame()
    if module == "device":
        df = df[df["in_model"]].reset_index(drop=True)
    names = [n for n in npz_features(module, df) if not TIME_COL.search(n)]
    names = [n for n in names if not re.search(STATIC_RX, n)]
    X = df[names].astype(np.float32)
    out = df[ID_COLS].copy()
    out["user"] = norm_user(out["user"])
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    if module in COUNTER_MODULES:
        keep = [n for n in names if not re.search(COUNTER_RX, n)]
        ts = ((out["timestamp"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).to_numpy(np.int64)
        X = X[keep].copy()
        X[f"n_prev{ROLL_DAYS}d_log1p"] = np.log1p(prev_window_count(out["user"].to_numpy(), ts, ROLL_DAYS))
    return pd.concat([out.reset_index(drop=True), X.reset_index(drop=True)], axis=1)


def volume_frame(model_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """cell 11 via the model package's volume_tokens(): daily counts per (user, day) for the configured columns."""
    cfg = artifacts.load().model_config
    rows = []
    for m, f in model_frames.items():
        if f.empty:
            continue
        g = pd.DataFrame({"user": f["user"], "date": f["timestamp"].dt.normalize()})
        for mm, col, name in cfg["volume"]["columns"]:
            if mm != m:
                continue
            g[name] = 1.0 if col is None else (f[col].astype(np.float64) if col in f.columns else 0.0)
        rows.append(g.groupby(["user", "date"]).sum())
    if not rows:
        return pd.DataFrame()
    cols = [n for _, _, n in cfg["volume"]["columns"]]
    dc = pd.concat(rows, axis=1).groupby(level=[0, 1]).sum().reindex(columns=cols).fillna(0.0).reset_index()
    return inference_module().volume_tokens(dc, cfg)


def build_all(csv_dir, path_adapter: str | None = None) -> dict:
    """CSV folder (Data Agent export) -> per-module feature tables + the scorer's event table.
    path_adapter: None = original file preprocessing (default); a version name = experimental adapter (path_adapter.py)."""
    from pathlib import Path
    d = Path(csv_dir)
    mods = {}
    if (d / "logon.csv").exists():
        mods["authentication"] = authentication.build(d / "logon.csv")
    if (d / "email.csv").exists():
        mods["email"] = email.build(d / "email.csv")
    if (d / "device.csv").exists():
        mods["device"] = device.build(d / "device.csv")
    if (d / "file.csv").exists():
        mods["file"] = file.build(d / "file.csv", path_adapter=path_adapter)
    http_visits = pd.DataFrame()
    if (d / "http.csv").exists():
        mods["http"], http_visits = http.build(d / "http.csv")
    frames = {m: to_model_frame(m, f) for m, f in mods.items()}
    frames = {m: f for m, f in frames.items() if not f.empty}
    vol = volume_frame(frames)
    parts = list(frames.values()) + ([vol] if not vol.empty else [])
    events = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame(columns=ID_COLS)
    return {"modules": mods, "model_frames": frames, "volume": vol, "events": events, "http_visits": http_visits}


def contract_check(events: pd.DataFrame) -> dict:
    """Every model input column must be present, finite, and nothing else is required."""
    cfg = artifacts.load().model_config
    report = {}
    for m in cfg["modules"]:
        sub = events[events["module"] == m]
        feats = cfg["scaler"][m]["features"]
        missing = [c for c in feats if c not in events.columns]
        finite = bool(np.isfinite(sub[feats].to_numpy(np.float64)).all()) if (len(sub) and not missing) else None
        report[m] = {"rows": int(len(sub)), "features_expected": len(feats), "missing": missing, "all_finite": finite}
    return report
