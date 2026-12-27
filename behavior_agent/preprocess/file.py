"""File (file.csv) -> per-event features. Uses the file module's OWN code (notebooks/file/preprocessor.py, features.py,
encoding.py are imported, not copied) with the vocabularies / winsorised z-score saved in preprocessing_config.json, then the fusion
notebook's load_file (cell 7): numeric block + one-hot of the categorical ids (act_<id>, ext_<id>, shape_<id>) and the timestamp
rebuilt from the day + hour_sin/cos exactly as the fusion did."""
from __future__ import annotations

import importlib
import os
import tempfile

import numpy as np
import pandas as pd

from behavior_agent import artifacts
from behavior_agent.preprocess import path_adapter as path_adapter_mod


def _vocabs_and_scaler(cfg: dict):
    vocabs = {c["source"]: c["vocab"] for c in cfg["categorical_features"]}
    scaler = cfg["numeric_scaler"]["features"]
    return vocabs, scaler


def build(csv_path, path_adapter: str | None = None) -> pd.DataFrame:
    """path_adapter=None: original behaviour (reference). path_adapter="path_adapter_v1": experimental, see path_adapter.py;
    only the filename column given to the UNCHANGED preprocessing differs, reports keep the original path."""
    a = artifacts.load()
    features, encoding = artifacts.file_module_imports()
    preprocessor = importlib.import_module("preprocessor")
    original = None
    tmp = None
    if path_adapter is not None:
        if path_adapter not in path_adapter_mod.VERSIONS:
            raise ValueError(f"unknown path adapter {path_adapter!r} (available: {path_adapter_mod.VERSIONS})")
        raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        adapted, original = path_adapter_mod.adapt_frame(raw, path_adapter)
        fd, tmp = tempfile.mkstemp(suffix="_file.csv"); os.close(fd)
        adapted.to_csv(tmp, index=False)
        csv_path = tmp
    preprocessor.FILE_CSV = type(preprocessor.FILE_CSV)(csv_path)      # the notebook reads a module-level path
    try:
        df, rejected, stats = preprocessor.load_and_validate()
    finally:
        if tmp is not None:
            os.unlink(tmp)
    if df.empty:
        return pd.DataFrame()
    df = features.build_events(df)
    vocabs, scaler = _vocabs_and_scaler(a.file_config)
    assert list(scaler) == list(encoding.LOG_FEATURES), "file scaler order differs from encoding.LOG_FEATURES"
    cat, num, num_names = encoding.encode(df, vocabs, scaler)
    assert num_names == [c["name"] for c in a.file_config["numeric_features"]], "file numeric feature order differs from training"

    # ---- fusion cell 7, load_file ----
    num = num.astype(np.float32)
    hs, hc = num[:, num_names.index("hour_sin")], num[:, num_names.index("hour_cos")]
    tod = np.round((np.arctan2(hs, hc) / (2 * np.pi) * 86400) % 86400).astype(np.int64) % 86400
    day = df["calendar_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    ts = day * 86400 + tod
    out = pd.DataFrame({"module": "file", "event_id": df["id"].astype(str).to_numpy(), "user": df["user"].astype(str).to_numpy(),
                        "pc": df["pc"].astype(str).to_numpy(), "timestamp": pd.to_datetime(ts, unit="s").to_numpy(),
                        "activity": df["activity"].astype(str).to_numpy(), "filename": df["filename"].astype(str).to_numpy(),
                        "true_timestamp": df["timestamp"].to_numpy()})
    for j, n in enumerate(num_names):
        out[n] = num[:, j]
    for k, nm in [(0, "act"), (1, "ext"), (2, "shape")]:
        src = list(encoding.CAT_FEATURES.values())[k]
        for v in sorted(set(vocabs[src].values())):
            out[f"{nm}_{v}"] = (cat[:, k] == v).astype(np.float32)
    for c in ("ext", "path_shape"):
        out[c] = df[c].astype(str).to_numpy()
    for c in ("gap_prev_s", "events_so_far_in_day", "t_since_day_first_s"):
        out[f"raw_{c}"] = df[c].to_numpy(dtype=float)
    if original is not None:                                            # reports show the real path, the model saw the surrogate
        out["adapted_filename"] = out["filename"]
        out["filename"] = original.str.strip().loc[df["orig_row"].to_numpy()].replace("", "<MISSING>").to_numpy()
        # investigation attributes of the real path (never model inputs: to_model_frame selects the training features)
        lut = {k: path_adapter_mod.describe(*k) for k in set(zip(out["filename"], out["user"]))}
        for c in ("original_ext", "file_category", "folder_category"):
            out[c] = [lut[k][c] for k in zip(out["filename"], out["user"])]
    out.attrs["rejected"] = len(rejected)
    out.attrs["path_adapter"] = path_adapter
    return out
