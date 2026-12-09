"""Frozen preprocessing artifacts produced by the training notebooks on CERT r6.2 (fit block <= 2010-07-31 unless stated).

They are NEVER refitted on Data Agent data: new events are converted with exactly the numbers the model was trained with."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREPROC_DIR = ROOT / "notebooks_preprocessing"
MODEL_DIR = ROOT / "output fusion lekhra" / "cyberia_behavior_model"

# Organisation settings (not training parameters): what counts as an internal e-mail address.
INTERNAL_DOMAIN = "company.com"          # CERT used 'dtaa.com'; decided by the user for the Data Agent deployment


def _first(*names: str) -> Path:
    for n in names:
        hits = sorted(PREPROC_DIR.rglob(n))      # files live in one subfolder per module (device/, logon/, mail/, file/ ...)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"missing preprocessing artifact: one of {names} in {PREPROC_DIR}")


@dataclass
class Artifacts:
    auth_spec: dict
    logon_profiles: pd.DataFrame            # Logon rows of user_logon_profiles.parquet
    logoff_causal_profiles: pd.DataFrame    # user_logoff_causal_profiles.parquet (the Logoff profile the model uses)
    email_spec: dict
    device_meta: dict                       # device sequences.json
    file_config: dict                       # file preprocessing_config.json
    model_config: dict                      # fusion config.json
    paths: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def load() -> Artifacts:
    p = {
        "auth_spec": _first("authentication_event_feature_spec.json"),
        "logon_profiles": _first("user_logon_profiles.parquet", "user_logon_profiles (1).parquet"),
        "logoff_causal_profiles": _first("user_logoff_causal_profiles.parquet"),
        "email_spec": _first("email_event_feature_spec.json"),
        "device_meta": _first("sequences.json"),
        "file_config": _first("preprocessing_config.json"),
        "model_config": MODEL_DIR / "config.json",
    }
    lp = pd.read_parquet(p["logon_profiles"])
    a = Artifacts(
        auth_spec=json.loads(p["auth_spec"].read_text(encoding="utf-8")),
        logon_profiles=lp[lp["activity"] == "Logon"].reset_index(drop=True),
        logoff_causal_profiles=pd.read_parquet(p["logoff_causal_profiles"]),
        email_spec=json.loads(p["email_spec"].read_text(encoding="utf-8")),
        device_meta=json.loads(p["device_meta"].read_text(encoding="utf-8")),
        file_config=json.loads(p["file_config"].read_text(encoding="utf-8")),
        model_config=json.loads(p["model_config"].read_text(encoding="utf-8")),
        paths={k: str(v) for k, v in p.items()},
    )
    check(a)
    return a


def check(a: Artifacts) -> None:
    """Fail loudly if an artifact is not the one the model was trained with."""
    assert set(a.device_meta.get("vocabs", {})) == {"activity", "pc"} and "scaler" in a.device_meta, "sequences.json is not the DEVICE one"
    assert a.auth_spec.get("module") == "authentication" and a.email_spec.get("module") == "email"
    thr = a.auth_spec["alert_thresholds"]["logoff_causal_by_rank"]
    g = a.logoff_causal_profiles[a.logoff_causal_profiles["user"] == "__GLOBAL__"].set_index("rank")["alert_threshold_z"]
    assert all(abs(g[int(k)] - v) < 1e-6 for k, v in thr.items()), "logoff profile is not the CAUSAL one used by the model"
    thr = a.auth_spec["alert_thresholds"]["logon_by_rank"]
    g = a.logon_profiles[a.logon_profiles["user"] == "__GLOBAL__"].set_index("rank")["alert_threshold_z"]
    assert all(abs(g[int(k)] - v) < 1e-6 for k, v in thr.items()), "logon profile thresholds differ from the spec"


def file_module_imports():
    """The file module's own code (features.py, encoding.py) is imported, not copied."""
    file_dir = str(PREPROC_DIR / "file")
    if file_dir not in sys.path:
        sys.path.insert(0, file_dir)
    import encoding, features  # noqa: E401
    return features, encoding
