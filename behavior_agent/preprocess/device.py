"""Device (device.csv) -> per-event features, ported from `01_devicesequences_v3.ipynb` (cells 2, 4, 8, 10, 12, 14, 20, 24) and the
fusion notebook's load_device (cell 7: X_num of the kept events + is_connect).

Only the fitted parts come from the notebook's saved sequences.json: StandardScaler mean/std, and the primary PC of CERT users
(not needed: a user without fit-period events uses the notebook's fallback = most frequent PC over all of the user's data).
Input rule applied by the Data Agent export (CERT convention): Disconnect rows have an empty file_tree -> ft_n_paths = 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from behavior_agent import artifacts

MAX_SEQ_LEN = 32
MAX_SESSION_MIN = 1440
MAX_GAP_MIN = 1440
NUMERIC_FEATURES = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_weekend',
                    'gap_log', 'session_log', 'is_primary_pc', 'first_time_pc', 'ft_n_paths']


def pair_sessions(frame, max_min):
    """cell 12, unchanged."""
    s = frame[['user', 'pc', 'date', 'id', 'activity']].copy()
    s['_o'] = (s['activity'] != 'Connect').astype(int)
    s = s.sort_values(['user', 'pc', 'date', '_o', 'id'], kind='stable')
    orig = s.index.to_numpy()
    u, p, a, t = s['user'].to_numpy(), s['pc'].to_numpy(), s['activity'].to_numpy(), s['date'].to_numpy()
    same = (u[:-1] == u[1:]) & (p[:-1] == p[1:])
    pair = same & (a[:-1] == 'Connect') & (a[1:] == 'Disconnect')
    dur = np.clip((t[1:] - t[:-1]).astype('timedelta64[s]').astype(np.float64) / 60, 0, max_min)
    out = pd.Series(0.0, index=frame.index)
    out.loc[orig[:-1][pair]] = dur[pair]
    out.loc[orig[1:][pair]] = dur[pair]
    return out


def build(csv_path) -> pd.DataFrame:
    a = artifacts.load()
    # ---- cell 4 ----
    df_raw = pd.read_csv(csv_path, dtype={'id': str, 'user': str, 'pc': str, 'file_tree': str, 'activity': str})
    if df_raw.empty:
        return pd.DataFrame()
    ts = pd.to_datetime(df_raw['date'], format='%m/%d/%Y %H:%M:%S', errors='coerce')
    if ts.isna().mean() > 0.01:
        ts = pd.to_datetime(df_raw['date'], errors='coerce')
    df_raw['date'] = ts
    df_raw = df_raw.dropna(subset=['date']).reset_index(drop=True)
    df_raw['user'] = df_raw['user'].str.split('/').str[-1]
    # ---- cell 8 ----
    df = df_raw.copy().drop_duplicates()
    df['_act_order'] = (df['activity'] != 'Connect').astype(int)
    df = df.sort_values(['user', 'date', '_act_order', 'id'], kind='stable').reset_index(drop=True).drop(columns='_act_order')
    df['day'] = df['date'].dt.normalize()
    # ---- cell 10 ----
    df['hour_frac'] = df['date'].dt.hour + df['date'].dt.minute / 60 + df['date'].dt.second / 3600
    df['hour_sin'] = np.sin(2 * np.pi * df['hour_frac'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour_frac'] / 24)
    df['dow'] = df['date'].dt.dayofweek
    df['dow_sin'] = np.sin(2 * np.pi * df['dow'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dow'] / 7)
    df['is_weekend'] = (df['dow'] >= 5).astype(int)
    prev = df.groupby('user')['date'].shift(1)
    df['gap_min'] = ((df['date'] - prev).dt.total_seconds() / 60).fillna(MAX_GAP_MIN).clip(0, MAX_GAP_MIN)
    df['gap_log'] = np.log1p(df['gap_min'])
    # ---- cell 12 ----
    df['session_min'] = pair_sessions(df, MAX_SESSION_MIN)
    df['session_log'] = np.log1p(df['session_min'])
    # ---- cell 14 (primary PC: no CERT fit-period events for Data Agent users -> notebook fallback, mode over the user's data) ----
    mode_pc = lambda x: x.value_counts().index[0]
    primary = df.groupby('user')['pc'].agg(mode_pc)
    df['is_primary_pc'] = (df['pc'] == df['user'].map(primary)).astype(int)
    df['first_time_pc'] = (df.groupby(['user', 'pc']).cumcount() == 0).astype(int)
    ft = df['file_tree'].fillna('')
    df['ft_n_paths'] = np.where(ft.str.len() == 0, 0, ft.str.count(';') + 1)
    # ---- cell 20 (StandardScaler fitted on the CERT fit period, from sequences.json) ----
    mean = np.array([a.device_meta['scaler']['mean'][f] for f in NUMERIC_FEATURES])
    std = np.array([a.device_meta['scaler']['std'][f] for f in NUMERIC_FEATURES])
    Z = ((df[NUMERIC_FEATURES].to_numpy(np.float64) - mean) / std).astype(np.float32)
    # ---- cell 24: only the first MAX_SEQ_LEN events of a user-day enter sequences.npz (and therefore the model) ----
    df['day_id'] = df.groupby(['user', 'day'], sort=True).ngroup()
    df['pos'] = df.groupby('day_id').cumcount()
    keep = (df['pos'] < MAX_SEQ_LEN).to_numpy()
    # ---- fusion cell 7, load_device ----
    out = pd.DataFrame({"module": "device", "event_id": df['id'].astype(str).to_numpy(), "user": df['user'].astype(str).to_numpy(),
                        "pc": df['pc'].astype(str).to_numpy(), "timestamp": df['date'].to_numpy(), "activity": df['activity'].to_numpy(),
                        "in_model": keep, "file_tree": ft.to_numpy()})
    for j, f in enumerate(NUMERIC_FEATURES):
        out[f] = Z[:, j]
        if f in ('gap_log', 'session_log', 'ft_n_paths', 'is_primary_pc', 'first_time_pc'):
            out[f"raw_{f}"] = df[f].to_numpy()
    out["is_connect"] = (df['activity'] == 'Connect').astype(np.float32).to_numpy()
    return out
