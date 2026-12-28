"""Cold start: which inputs need history, the documented 30-day bias, provisional alerts, file vocabulary compatibility,
and the Behavior Agent's missing-history handling (no 127-event rule)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from behavior_agent import history, scoring
from behavior_agent.preprocess import fusion
from behavior_agent.simulate.build import build


@pytest.fixture(scope="module")
def sims(tmp_path_factory):
    out = {}
    for profile in ("cert", "windows"):
        d = tmp_path_factory.mktemp(profile) / "t"
        build(d, seed=5, attack=None, days=40, file_profile=profile)
        out[profile] = fusion.build_all(d / "cert")
    return out


def test_feature_classes():
    fc = history.feature_classes()
    assert fc["authentication"]["n_prev30d_log1p"] == "long" and fc["email"]["n_prev30d_log1p"] == "long"
    assert all(c == "long" for f, c in fc["volume"].items() if f.endswith("_vs30d"))
    assert fc["file"]["is_new_path_for_user"] == "short" and fc["device"]["first_time_pc"] == "short"
    assert fc["authentication"]["gap_prev_log1p_scaled"] == "short" and fc["http"]["n_new_domain_log1p"] == "short"
    assert fc["file"]["act_2"] == "immediate" and fc["authentication"]["logon_while_open"] == "immediate"
    assert history.roll_days() == 30                                          # the model's own window, not a new rule


def test_30_day_features_are_biased_for_a_new_employee(sims):
    """Documents the cold-start bias of the frozen features (they are not changed): with no earlier day the volume baseline is
    0 (divided by roll_days anyway) so *_vs30d == log1p(count); n_prev30d grows during the first 30 days."""
    v = sims["cert"]["volume"].sort_values("timestamp")
    first = v.iloc[0]
    assert first["authentication_n_vs30d"] == pytest.approx(first["authentication_n_day_log1p"], abs=1e-5)
    ev = sims["cert"]["events"]
    for m in ("authentication", "email"):                                    # the model input itself
        a = ev[ev["module"] == m].sort_values("timestamp")
        hd = (pd.to_datetime(a["timestamp"]).dt.normalize() - pd.to_datetime(ev["timestamp"]).min().normalize()).dt.days
        assert a.loc[hd < 7, "n_prev30d_log1p"].mean() < a.loc[hd >= 30, "n_prev30d_log1p"].mean()


def test_provisional_rule():
    s = pd.DataFrame({"module": ["volume", "file", "email", "volume"], "event_id": list("abcd"), "user": "U",
                      "timestamp": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-03-01"]),
                      "alert": [1, 1, 0, 1], "top_feature": ["authentication_n_vs30d", "act_2", "n_prev30d_log1p", "file_n_vs30d"]})
    a = history.annotate(s)
    assert a["provisional"].tolist() == [True, False, False, False]          # immediate input / no alert / history complete
    assert a["history_days"].tolist() == [0, 1, 2, 59]


def test_file_feature_compatibility(sims):
    f = sims["cert"]["modules"]["file"]; ext = [c for c in f if c.startswith("ext_")]; sh = [c for c in f if c.startswith("shape_")]
    assert (f[ext].sum(1) == 1).all() and (f[sh].sum(1) == 1).all()           # CERT-shaped paths: inside the vocabulary
    w = sims["windows"]["modules"]["file"]
    assert (w[[c for c in w if c.startswith("shape_")]].sum(1) == 0).all()   # nested paths -> OTHER (outside the vocabulary)
    assert (w[[c for c in w if c.startswith("ext_")]].sum(1) == 0).mean() > 0.5   # docx/xlsx/... -> unknown extension
    cols = scoring.scorer().cfg["scaler"]["file"]["features"]
    assert all(c in sims["windows"]["events"].columns for c in cols)          # same model columns, same order source
