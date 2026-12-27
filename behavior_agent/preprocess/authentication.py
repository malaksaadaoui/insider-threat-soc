"""Authentication (logon.csv) -> causal per-event features, ported from `logonn-preprocessing (9).ipynb`.

Cells reproduced: 4 (constants), 9 (clean_logon), 13 (add_event_features), 15 (circular_profile / robust_z), 17 (logon_rank and
build_rank_scores), 21 (add_causal_event_features, causal Logoff score, alert_ratio / is_unusual_time, z-score of 4 columns).
The ONLY difference with the notebook: hour profiles, alert thresholds and z-score parameters are not fitted here, they are
read from the notebook's own outputs (user_logon_profiles / user_logoff_causal_profiles / authentication_event_feature_spec).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from behavior_agent import artifacts

# ---- cell 4 ----
SCHEMA = ["id", "date", "user", "pc", "activity"]
REQUIRED_FIELDS = ["date", "user", "pc", "activity"]
TS_FORMAT = "%m/%d/%Y %H:%M:%S"
VALID_ACTIVITIES = {"Logon", "Logoff"}
EVENT_FEATURES = [
    "minute_sin", "minute_cos", "dow_sin", "dow_cos", "is_weekend",
    "activity_Logon", "logon_rank", "logoff_rank_causal",
    "is_new_user_pc_pair", "pc_changed_from_prev_event",
    "alert_ratio", "is_unusual_time",
    "gap_prev_log1p", "has_prev_event", "events_so_far_log1p", "t_since_day_first_log1p",
    "session_log1p", "orphan_logoff", "logon_while_open",
]
EVENT_SCALE_COLS = ["gap_prev_log1p", "events_so_far_log1p", "t_since_day_first_log1p", "session_log1p"]
MIN_SCALE_MIN = 1.0
MAX_Z = 10.0
MAX_ALERT_RATIO = 5.0
LOGON_RANK_CAP = 3
EVENT_RANK_CAP = LOGON_RANK_CAP


# ---- cell 9 ----
def _mask_blank(s: pd.Series) -> pd.Series:
    st = s.astype("string").str.strip()
    return st.isna() | st.eq("") | st.str.lower().eq("nan")


def clean_logon(raw: pd.DataFrame):
    events = raw.copy(deep=False)
    excl = {}

    def drop(mask, reason):
        nonlocal events
        excl[reason] = int(mask.sum())
        if mask.any():
            events = events.loc[~mask]

    for col in REQUIRED_FIELDS + ["id"]:
        if col in events.columns:
            events[col] = events[col].astype("string").str.strip()
    miss_mask = pd.Series(False, index=events.index)
    for col in REQUIRED_FIELDS:
        miss_mask = miss_mask | _mask_blank(events[col])
    drop(miss_mask, "missing_required")
    events["activity"] = events["activity"].astype("string").str.strip().str.capitalize()
    drop(~events["activity"].isin(VALID_ACTIVITIES), "unexpected_activity")
    events["timestamp"] = pd.to_datetime(events["date"], format=TS_FORMAT, errors="coerce")
    drop(events["timestamp"].isna(), "invalid_timestamp")
    dup_cols = [c for c in ("id", "timestamp", "user", "pc", "activity") if c in events.columns]
    drop(events.duplicated(subset=dup_cols, keep="first"), "exact_duplicate")
    events = events.sort_values(["timestamp", "user", "pc", "activity"], kind="mergesort").reset_index(drop=True)
    events["user"] = events["user"].astype("category")
    events["pc"] = events["pc"].astype("category")
    events["activity"] = events["activity"].astype("category")
    return events, excl


# ---- cell 13 ----
def add_event_features(events: pd.DataFrame) -> pd.DataFrame:
    frame = events.sort_values(["timestamp", "user", "pc", "activity"], kind="mergesort").reset_index(drop=True)
    ts = frame["timestamp"]
    h = ts.dt.hour.astype("int8")
    dow = ts.dt.dayofweek.astype("int8")
    is_new = (~frame.duplicated(subset=["user", "pc"], keep="first")).astype("int8")
    return frame.assign(
        date=ts.dt.normalize(), hour=h, day_of_week=dow, is_weekend=(dow >= 5).astype("int8"),
        activity_Logon=(frame["activity"].astype("string") == "Logon").astype("int8"),
        activity_Logoff=(frame["activity"].astype("string") == "Logoff").astype("int8"),
        is_new_user_pc_pair=is_new,
    )


# ---- cell 15 ----
def circ_diff(a, b):
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 720.0) % 1440.0 - 720.0


def robust_z(minute, center, mad):
    scale = np.maximum(np.asarray(mad, dtype=float), MIN_SCALE_MIN)
    return np.abs(circ_diff(minute, center)) / (1.4826 * scale)


# ---- cell 17 (scoring half of build_rank_scores; the fitted half is replaced by the saved profiles) ----
def rank_scores(events: pd.DataFrame, activity_mask: pd.Series, rank_col: str, profiles: pd.DataFrame):
    personal = profiles[~profiles["user"].astype(str).str.startswith("__")]
    glob = profiles[profiles["user"] == "__GLOBAL__"]
    glob_all = profiles[profiles["user"] == "__GLOBAL_ALL_RANKS__"].iloc[0]
    global_centers = np.full(LOGON_RANK_CAP + 1, glob_all["usual_minute"], dtype=np.float32)
    global_mads = np.full(LOGON_RANK_CAP + 1, glob_all["mad_min"], dtype=np.float32)
    thresholds = {}
    for r in glob.itertuples():
        if 0 <= int(r.rank) <= LOGON_RANK_CAP:
            global_centers[int(r.rank)] = r.usual_minute
            global_mads[int(r.rank)] = r.mad_min
        thresholds[int(r.rank)] = float(r.alert_threshold_z)
    fallback_threshold = float(glob_all["alert_threshold_z"])

    user_keys = events["user"].astype(str).str.strip().str.upper().to_numpy()
    ranks = np.clip(events[rank_col].to_numpy(dtype=np.int8), 0, LOGON_RANK_CAP)
    centers = global_centers[ranks].copy()
    mads = global_mads[ranks].copy()
    lookup = personal.set_index(["user", "rank"])[["usual_minute", "mad_min"]]
    positions = lookup.index.get_indexer(pd.MultiIndex.from_arrays([user_keys, ranks], names=["user", "rank"]))
    matched = positions >= 0
    if matched.any():
        prof_values = lookup.to_numpy(dtype=np.float32)
        centers[matched] = prof_values[positions[matched], 0]
        mads[matched] = prof_values[positions[matched], 1]
    weak_scale = ~np.isfinite(mads) | (mads < MIN_SCALE_MIN)
    mads[weak_scale] = global_mads[ranks[weak_scale]]
    mads = np.maximum(np.nan_to_num(mads, nan=MIN_SCALE_MIN), MIN_SCALE_MIN)

    raw_z = robust_z(events["minute_of_day"].to_numpy(dtype=float), centers, mads)
    raw_z = np.nan_to_num(raw_z, nan=0.0, posinf=MAX_Z, neginf=0.0)
    threshold_arr = np.array([thresholds.get(int(r), fallback_threshold) for r in ranks], dtype=np.float32)
    act = activity_mask.to_numpy()
    ratio_raw = raw_z / np.maximum(threshold_arr.astype(np.float64), 1e-6)
    unusual = (act & (ratio_raw > 1.0)).astype("int8")
    ratio = np.where(act, np.minimum(ratio_raw, MAX_ALERT_RATIO), 0.0).astype("float32")
    return ratio, unusual, matched


# ---- cell 21 ----
def add_causal_event_features(ev: pd.DataFrame) -> pd.DataFrame:
    u, p, ts, day = ev["user"], ev["pc"], ev["timestamp"], ev["date"]
    is_on = ev["activity"].astype(str).eq("Logon"); is_off = ~is_on
    out = pd.DataFrame(index=ev.index)
    gap = ts.groupby(u, observed=True).diff().dt.total_seconds()
    out["has_prev_event"] = gap.notna().astype("int8")
    out["gap_prev_log1p"] = np.log1p(gap.fillna(0.0).clip(lower=0)).astype("float32")
    out["events_so_far_log1p"] = np.log1p(ev.groupby([u, day], observed=True).cumcount().to_numpy()).astype("float32")
    first_of_day = ts.groupby([u, day], observed=True).transform("first")
    out["t_since_day_first_log1p"] = np.log1p((ts - first_of_day).dt.total_seconds().clip(lower=0)).astype("float32")
    prev_pc = p.astype(str).groupby(u, observed=True).shift(1)
    out["pc_changed_from_prev_event"] = (prev_pc.notna() & (prev_pc != p.astype(str))).astype("int8")
    g = [u, p]; off_i = is_off.astype("int32")
    prev_act = ev["activity"].astype(str).groupby(g, observed=True).shift(1)
    open_before = prev_act.eq("Logon")
    last_on = ts.where(is_on).groupby(g, observed=True).ffill()
    sess = (ts - last_on).dt.total_seconds().where(is_off & open_before, 0.0).fillna(0.0).clip(lower=0)
    out["session_log1p"] = np.log1p(sess).astype("float32")
    out["orphan_logoff"] = (is_off & ~open_before).astype("int8")
    out["logon_while_open"] = (is_on & open_before).astype("int8")
    out["logoff_rank_causal"] = np.where(is_off, np.minimum(off_i.groupby([u, day], observed=True).cumsum(), EVENT_RANK_CAP), 0).astype("int8")
    return out


def build(csv_path) -> pd.DataFrame:
    """logon.csv -> one row per event: ids, readable context, and the per-event matrix exactly as in
    authentication_event_model_data.npz (X_event_scaled with `_scaled` names for the 4 z-scored columns)."""
    a = artifacts.load()
    raw = pd.read_csv(csv_path, usecols=SCHEMA, dtype={c: "string" for c in SCHEMA}, low_memory=False)
    raw.columns = [c.strip() for c in raw.columns]
    if raw.empty:
        return pd.DataFrame()
    events, _ = clean_logon(raw)
    if events.empty:
        return pd.DataFrame()
    events = add_event_features(events)
    events["minute_of_day"] = (events["timestamp"].dt.hour * 60 + events["timestamp"].dt.minute
                               + events["timestamp"].dt.second / 60).astype("float32")
    on, off = events["activity_Logon"].eq(1), events["activity_Logoff"].eq(1)

    lg = events.loc[on, ["user", "date", "timestamp"]].sort_values(["user", "date", "timestamp"], kind="mergesort")
    events["logon_rank"] = np.zeros(len(events), dtype=np.int8)
    events.loc[lg.index, "logon_rank"] = np.minimum((lg.groupby(["user", "date"], observed=True).cumcount().to_numpy() + 1).astype(np.int8), LOGON_RANK_CAP)
    events["logon_rank"] = events["logon_rank"].astype("int8")

    ratio_on, unusual_on, prof_on = rank_scores(events, on, "logon_rank", a.logon_profiles)
    causal = add_causal_event_features(events)
    for c in causal.columns:
        events[c] = causal[c].to_numpy()
    ratio_off_c, unusual_off_c, prof_off = rank_scores(events, off, "logoff_rank_causal", a.logoff_causal_profiles)
    events["alert_ratio"] = np.where(on, ratio_on, ratio_off_c).astype("float32")
    events["is_unusual_time"] = np.where(on, unusual_on, unusual_off_c).astype("int8")
    events["minute_sin"] = np.sin(2 * np.pi * events["minute_of_day"].to_numpy() / 1440.0).astype("float32")
    events["minute_cos"] = np.cos(2 * np.pi * events["minute_of_day"].to_numpy() / 1440.0).astype("float32")
    events["dow_sin"] = np.sin(2 * np.pi * events["day_of_week"].to_numpy() / 7.0).astype("float32")
    events["dow_cos"] = np.cos(2 * np.pi * events["day_of_week"].to_numpy() / 7.0).astype("float32")

    X = events[EVENT_FEATURES].to_numpy(dtype=np.float32, copy=True)
    out = pd.DataFrame({
        "module": "authentication", "event_id": events["id"].astype(str).to_numpy(),
        "user": events["user"].astype(str).to_numpy(), "pc": events["pc"].astype(str).to_numpy(),
        "timestamp": events["timestamp"].to_numpy(), "activity": events["activity"].astype(str).to_numpy(),
        "personal_hour_profile": np.where(on, prof_on, prof_off),     # False = no personal profile -> global profile of the rank
    })
    sc = a.auth_spec["scaler"]
    for j, c in enumerate(EVENT_FEATURES):
        if c in EVENT_SCALE_COLS:
            valid = (X[:, EVENT_FEATURES.index("has_prev_event")] == 1) if c == "gap_prev_log1p" else (X[:, j] > 0) if c == "session_log1p" else np.ones(len(X), bool)
            out[f"{c}_scaled"] = np.where(valid, (X[:, j] - sc[c]["mean"]) / sc[c]["std"], 0.0).astype(np.float32)
            out[f"raw_{c}"] = X[:, j]
        else:
            out[c] = X[:, j]
    return out
