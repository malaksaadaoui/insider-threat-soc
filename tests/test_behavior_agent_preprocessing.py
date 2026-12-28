"""Parity tests: the CYBERIA preprocessing must give the SAME values as the original training notebooks.

The notebook code is not copied here: functions and cells are read from the .ipynb files at test time and executed on the same
Data Agent export, then compared value by value with behavior_agent.preprocess.*.
Input: data/pipeline/synthetic (LLM-generated Data Agent events) - created by the pipeline export; the test is skipped without it."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from behavior_agent import artifacts
from behavior_agent.preprocess import authentication, device, email, file, fusion, http

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
DATA = ROOT / "data" / "pipeline" / "unified"
pytestmark = pytest.mark.skipif(not (DATA / "logon.csv").exists(), reason="run `python -m behavior_agent.pipeline run --no-llm` first")


def cells(nb_name: str) -> list[str]:
    nb = json.loads(next(NB.rglob(nb_name)).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def nb_functions(nb_name: str, names: set[str], ns: dict) -> dict:
    """Execute only the named top-level function definitions of a notebook in namespace `ns`."""
    for src in cells(nb_name):
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module([node], []), nb_name, "exec"), ns)
    missing = names - set(ns)
    assert not missing, f"{nb_name}: functions not found {missing}"
    return ns


def cell_with(nb_name: str, marker: str) -> str:
    hits = [c for c in cells(nb_name) if marker in c]
    assert len(hits) == 1, f"{nb_name}: {len(hits)} cells contain {marker!r}"
    return hits[0]


def close(a, b, tol=1e-5):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return a.shape == b.shape and np.allclose(a, b, atol=tol, rtol=0, equal_nan=True)


# ---------------------------------------------------------------- authentication
def test_authentication_matches_notebook():
    LOGON = "logonn-preprocessing (9).ipynb"
    ns = {"np": np, "pd": pd}
    ns.update(TS_FORMAT=authentication.TS_FORMAT, REQUIRED_FIELDS=authentication.REQUIRED_FIELDS, VALID_ACTIVITIES=authentication.VALID_ACTIVITIES,
              LOGON_RANK_CAP=3, EVENT_RANK_CAP=3, MIN_SCALE_MIN=1.0)
    nb_functions(LOGON, {"_mask_blank", "clean_logon", "add_event_features", "add_causal_event_features", "circ_diff", "robust_z"}, ns)
    raw = pd.read_csv(DATA / "logon.csv", usecols=authentication.SCHEMA, dtype={c: "string" for c in authentication.SCHEMA})
    ev, _ = ns["clean_logon"](raw)
    ev = ns["add_event_features"](ev)
    causal = ns["add_causal_event_features"](ev)
    ours = authentication.build(DATA / "logon.csv")
    assert list(ours["event_id"]) == list(ev["id"].astype(str))                      # same rows, same order
    for c in ["is_new_user_pc_pair", "activity_Logon", "is_weekend"]:
        assert close(ours[c], ev[c]), c
    for c in ["has_prev_event", "pc_changed_from_prev_event", "orphan_logoff", "logon_while_open", "logoff_rank_causal"]:
        assert close(ours[c], causal[c]), c
    for c in ["gap_prev_log1p", "events_so_far_log1p", "t_since_day_first_log1p", "session_log1p"]:
        assert close(ours[f"raw_{c}"], causal[c]), c
    # z-score exactly as cell 21, with the saved fit-block parameters
    sc = artifacts.load().auth_spec["scaler"]
    valid = causal["has_prev_event"].to_numpy() == 1
    exp = np.where(valid, (causal["gap_prev_log1p"].to_numpy(np.float32) - sc["gap_prev_log1p"]["mean"]) / sc["gap_prev_log1p"]["std"], 0.0)
    assert close(ours["gap_prev_log1p_scaled"], exp)
    # unusual-time flag is defined from the ratio (notebook check: flag <=> ratio > 1, ratio in [0, 5])
    assert ((ours["alert_ratio"] > 1.0) == (ours["is_unusual_time"] == 1)).all()
    assert ours["alert_ratio"].between(0, 5).all()


def test_authentication_hour_profile_uses_saved_profiles():
    """A known CERT user with a personal profile, and an unknown user (global profile of the rank), checked by hand."""
    a = artifacts.load()
    prof = a.logon_profiles[a.logon_profiles["source"] == "user_rank"].iloc[0]
    user, rank = prof["user"], int(prof["rank"])
    assert rank == 1
    m = int(round(prof["usual_minute"])) % 1440
    t_usual = f"01/04/2011 {m // 60:02d}:{m % 60:02d}:00"
    t_odd = f"01/04/2011 {(m // 60 + 12) % 24:02d}:{m % 60:02d}:00"
    df = pd.DataFrame({"id": ["a", "b"], "date": [t_usual, t_odd], "user": [user, "NEWUSER"], "pc": ["PC-1", "PC-2"], "activity": ["Logon", "Logon"]})
    p = ROOT / "data" / "pipeline" / "_logon_profile_case.csv"; df.to_csv(p, index=False)
    out = authentication.build(p).set_index("event_id"); p.unlink()
    thr = a.auth_spec["alert_thresholds"]["logon_by_rank"]["1"]
    mad = max(prof["mad_min"], 1.0)
    z = abs(((m - prof["usual_minute"]) + 720) % 1440 - 720) / (1.4826 * mad)
    assert abs(out.loc["a", "alert_ratio"] - min(z / thr, 5.0)) < 1e-4 and bool(out.loc["a", "personal_hour_profile"])
    g = a.logon_profiles[(a.logon_profiles["user"] == "__GLOBAL__") & (a.logon_profiles["rank"] == 1)].iloc[0]
    mo = ((m // 60 + 12) % 24) * 60 + m % 60
    zg = abs(((mo - g["usual_minute"]) + 720) % 1440 - 720) / (1.4826 * max(g["mad_min"], 1.0))
    assert abs(out.loc["b", "alert_ratio"] - min(zg / thr, 5.0)) < 1e-4 and not bool(out.loc["b", "personal_hour_profile"])


# ---------------------------------------------------------------- email
def test_email_matches_notebook():
    EM = "email_preprocessing_events_causal.ipynb"
    src = cell_with(EM, "def email_event_sql(src: str) -> str:")
    con = duckdb.connect()
    load = cell_with(EM, "CREATE OR REPLACE TABLE email_raw AS")
    load = load.replace("read_csv('{EMAIL_PATH}', all_varchar=true, header=true, max_line_size=20000000)",
                        "read_csv('{EMAIL_PATH}', all_varchar=true, header=true, delim=',', quote='\"', escape='\"', max_line_size=20000000)")
    ns = {"con": con, "EMAIL_PATH": str(DATA / "email.csv").replace("\\", "/"), "time": __import__("time"), "display": lambda *a, **k: None,
          "INTERNAL_DOMAIN": artifacts.INTERNAL_DOMAIN, "BUSINESS_HOURS_START": 8, "BUSINESS_HOURS_END": 18, "LARGE_EMAIL_BYTES": 1_000_000}
    exec(load, ns)
    exec(src, ns)
    ref = con.execute("SELECT * FROM email_events ORDER BY ord").df()
    ours = email.build(DATA / "email.csv")
    assert list(ours["event_id"]) == list(ref["id"].astype(str))
    for c in email.EMAIL_EVENT_FEATURES:
        col = f"raw_{c}" if c in email.EMAIL_EVENT_SCALE_COLS else c
        assert close(ours[col], ref[c]), c
    sc = artifacts.load().email_spec["scaler"]
    for c in email.EMAIL_EVENT_SCALE_COLS:
        valid = ref["has_prev_event"].eq(1).to_numpy() if c == "gap_prev_log1p" else np.ones(len(ref), bool)
        assert close(ours[f"{c}_scaled"], np.where(valid, (ref[c] - sc[c]["mean"]) / sc[c]["std"], 0.0)), c


# ---------------------------------------------------------------- device
def test_device_matches_notebook():
    DV = "01_devicesequences_v3.ipynb"
    ns = {"np": np, "pd": pd, "DATA_PATH": DATA / "device.csv", "plt": None, "sns": None, "MAX_SEQ_LEN": 32, "TRAIN_FRAC": 0.70,
          "VAL_END_FRAC": 0.85, "DROP_KEY_DUPLICATES": False, "MAX_SESSION_MIN": 1440, "MAX_GAP_MIN": 1440, "print": lambda *a, **k: None}
    exec(cell_with(DV, "df_raw = pd.read_csv(DATA_PATH"), ns)
    exec(cell_with(DV, "df = df_raw.copy()"), ns)
    exec(cell_with(DV, "df['hour_frac'] = "), ns)
    exec(cell_with(DV, "def pair_sessions(frame, max_min):"), ns)           # includes the notebook's own toy test (asserts)
    ns["df"]["period"] = 0                                                   # no Data Agent user has CERT fit-period events
    exec(cell_with(DV, "mode_pc = lambda x:"), ns)
    ref = ns["df"]
    ours = device.build(DATA / "device.csv")
    assert list(ours["event_id"]) == list(ref["id"].astype(str))
    for c in ["gap_log", "session_log", "is_primary_pc", "first_time_pc", "ft_n_paths"]:
        assert close(ours[f"raw_{c}"], ref[c]), c
    meta = artifacts.load().device_meta["scaler"]
    for c in device.NUMERIC_FEATURES:
        assert close(ours[c], (ref[c] - meta["mean"][c]) / meta["std"][c], 1e-4), c
    assert (ours.loc[ours["activity"] == "Disconnect", "raw_ft_n_paths"] == 0).all()     # export rule: no file tree on Disconnect


# ---------------------------------------------------------------- file
def test_file_matches_training_encoding():
    features, encoding = artifacts.file_module_imports()
    cfg = artifacts.load().file_config
    ours = file.build(DATA / "file.csv")
    vocab = {c["source"]: c["vocab"] for c in cfg["categorical_features"]}
    # one-hot ids are the TRAINING vocabulary ids (act_2 = file_copy, ext_6 = txt, shape_3 = OWN_FOLDER ...)
    for src, nm in [("activity", "act"), ("ext", "ext"), ("path_shape", "shape")]:
        col = "activity" if src == "activity" else src
        for value, i in vocab[src].items():
            assert ((ours[col] == value) == (ours[f"{nm}_{i}"] == 1)).all(), (src, value)
    # winsorised z-score with the saved train parameters
    sc = cfg["numeric_scaler"]["features"]["gap_prev_log1p"]
    x = np.clip(np.log1p(ours["raw_gap_prev_s"]), sc["lo"], sc["hi"])
    assert close(ours["gap_prev_log1p"], np.nan_to_num((x - sc["mean"]) / sc["std"], nan=0.0), 1e-5)
    # fusion load_file: timestamp rebuilt from day + hour_sin/cos (float32) is within 2 s of the true time
    assert (abs(pd.to_datetime(ours["timestamp"]) - pd.to_datetime(ours["true_timestamp"])) <= pd.Timedelta("2s")).all()


# ---------------------------------------------------------------- http
def test_http_matches_notebooks(tmp_path):
    HT = "http-events-causal-pipeline-http-events-causal.ipynb"
    c1, c2 = cells(HT)[0], cells(HT)[1]
    c1 = c1.replace("DATA_PATH = find_http_csv()", f"DATA_PATH = Path(r'{DATA / 'http.csv'}')")
    c1 = c1.replace('OUTPUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("outputs")', f"OUTPUT_DIR = Path(r'{tmp_path}')")
    c1 = c1.replace("read_csv('{DATA_PATH}', all_varchar=true)", "read_csv('{DATA_PATH}', all_varchar=true, header=true, delim=',', quote='\"', escape='\"')")
    ns = {"print": lambda *a, **k: None}
    exec(c1, ns); exec(c2, ns)
    FU = "fusion-mel-sequences.ipynb"
    MOD = {}
    fns = {"np": np, "pd": pd, "re": re, "MOD": MOD, "find_all": lambda pat: [], "csv": __import__("csv"), "print": lambda *a, **k: None,
           "TIME_COL": fusion.TIME_COL, "HTTP_CATS": http.HTTP_CATS}
    nb_functions(FU, {"norm_user", "add_module", "load_http_events"}, fns)
    fns["load_http_events"](sorted((tmp_path / "http_events_causal").rglob("*.parquet")))
    ref = MOD["http"]
    tok, _ = http.build(DATA / "http.csv")
    ref_df = pd.DataFrame(ref["X"], columns=ref["names"]); ref_df["eid"] = ref["eid"]; ref_df["ts"] = ref["ts"]
    ours = tok.copy(); ours["ts"] = (pd.to_datetime(ours["timestamp"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    m = ref_df.merge(ours, left_on="eid", right_on="event_id", suffixes=("_ref", ""))
    assert len(m) == len(ref_df) == len(ours)
    assert (m["ts_ref"] == m["ts"]).all()
    for c in [n for n in ref["names"] if n in ours.columns]:
        assert close(m[f"{c}_ref"], m[c]), c
    for c in artifacts.load().model_config["scaler"]["http"]["features"]:
        assert c in ours.columns, c


# ---------------------------------------------------------------- fusion assembly
def test_fusion_frame_matches_model_contract():
    r = fusion.build_all(DATA)
    rep = fusion.contract_check(r["events"])
    for m, v in rep.items():
        assert not v["missing"] and v["all_finite"], (m, v)
    cfg = artifacts.load().model_config
    for m in ["authentication", "email"]:
        f = r["model_frames"][m]
        assert "n_prev30d_log1p" in f.columns and not any(re.search(fusion.COUNTER_RX, c) for c in f.columns if c not in fusion.ID_COLS)
    # n_prev30d is the notebook's prev_window_count
    FU = "fusion-mel-sequences.ipynb"
    ns = nb_functions(FU, {"prev_window_count"}, {"np": np})
    f = r["model_frames"]["email"]
    ts = ((f["timestamp"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).to_numpy()
    assert close(f["n_prev30d_log1p"], np.log1p(ns["prev_window_count"](f["user"].to_numpy(), ts, 30)))
    assert set(cfg["scaler"]["volume"]["features"]) <= set(r["volume"].columns)
