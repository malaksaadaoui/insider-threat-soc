"""Scoring service: only closed days, every token scored exactly once, outputs in the model's ranges."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from behavior_agent import scoring
from behavior_agent.preprocess import fusion

DATA = Path(__file__).resolve().parents[1] / "data" / "pipeline" / "unified"
pytestmark = pytest.mark.skipif(not (DATA / "logon.csv").exists(), reason="run `python -m behavior_agent.pipeline run --no-llm` first")


def test_incremental_scoring_once_and_closed_days(tmp_path):
    ev = fusion.build_all(DATA)["events"]
    days = sorted(pd.to_datetime(ev["timestamp"]).dt.normalize().unique())
    assert len(days) >= 2
    st = scoring.ScoreStore(tmp_path / "s.db")
    first = str(pd.Timestamp(days[0]).date())
    r1 = scoring.score_new(ev, st, first)
    n_day1 = int((pd.to_datetime(ev["timestamp"]).dt.normalize() == days[0]).sum())
    assert r1["n_scored"] == n_day1 and r1["n_skipped_open_day"] == len(ev) - n_day1
    r2 = scoring.score_new(ev, st, str(pd.Timestamp(days[-1]).date()))
    assert r2["n_scored"] == len(ev) - n_day1 and r2["n_already_scored"] == n_day1
    r3 = scoring.score_new(ev, st, str(pd.Timestamp(days[-1]).date()))
    assert r3["n_scored"] == 0
    s = st.all_scores()
    assert len(s) == len(ev) and not s.duplicated(["module", "event_id"]).any()
    assert s["event_risk"].between(0, 1).all() and (s["surprise"] >= 0).all() and set(s["alert"]) <= {0, 1}
    assert np.isfinite(s["surprise"]).all()
    st.close()
