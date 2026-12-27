"""behavior_agent/continual: curation, replay, CERT-free static check."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from behavior_agent.continual import data_curation as DC, replay
from behavior_agent.continual.config import ContinualConfig
from tests.test_continual_lora import random_windows

PKG = Path(__file__).resolve().parents[1] / "behavior_agent" / "continual"


def days_frame(users, start, n_days, per_day=10):
    rows = []
    for u, k in users.items():
        for d in pd.date_range(start, periods=n_days):
            rows += [{"user": u, "day": d.strftime("%Y-%m-%d")}] * (per_day * k)
    return pd.DataFrame(rows)


def test_quarantine_window_and_clean_days():
    cfg = ContinualConfig(window_days=60, quarantine_days=14, calib_days=14, user_cap=1.0)
    tok = days_frame({"A": 1, "B": 1}, "2026-01-01", 90)
    al = tok.drop_duplicates().assign(alert=0)
    al.loc[(al["user"] == "A") & (al["day"] == "2026-02-01"), "alert"] = 2
    cur = DC.curate(tok, al, "2026-03-31", cfg)
    allk = cur.train_days | cur.calib_days
    assert all("2026-01-16" <= d < "2026-03-17" for _, d in allk)          # [cycle-74, cycle-14)
    assert not any(d >= "2026-03-17" for _, d in allk)                     # quarantine never learnt
    assert ("A", "2026-02-01") not in allk and ("B", "2026-02-01") in allk # day with an alert excluded
    assert all(d >= "2026-03-03" for _, d in cur.calib_days) and all(d < "2026-03-03" for _, d in cur.train_days)
    r = cur.report["per_user"]["A"]
    assert r["excluded_alert"] == 1 and r["quarantine"] == 14


def test_analyst_labels_override():
    cfg = ContinualConfig(user_cap=1.0)
    tok = days_frame({"A": 1}, "2026-01-01", 90)
    al = tok.drop_duplicates().assign(alert=0)
    al.loc[al["day"] == "2026-02-01", "alert"] = 1
    lab = pd.DataFrame({"user": ["A", "A"], "day": ["2026-02-01", "2026-02-02"], "verdict": ["false_positive", "true_positive"]})
    cur = DC.curate(tok, al, "2026-03-31", cfg, lab)
    assert ("A", "2026-02-01") in cur.train_days and ("A", "2026-02-02") not in cur.train_days


def test_user_cap_is_respected():
    cfg = ContinualConfig(user_cap=0.10)
    users = {f"U{i:02d}": 1 for i in range(12)} | {"BIG": 8}                     # BIG has 8x the activity of anyone else
    tok = days_frame(users, "2026-01-01", 90)
    cur = DC.curate(tok, tok.drop_duplicates().assign(alert=0), "2026-03-31", cfg)
    shares = {u: r["training_share"] for u, r in cur.report["per_user"].items()}
    assert max(shares.values()) <= 0.10 + 0.01 and cur.report["per_user"]["BIG"]["dropped_by_user_cap"] > 0
    assert not cur.report["user_cap_raised"]


def test_user_cap_raised_to_equal_share_with_few_users():
    cfg = ContinualConfig(user_cap=0.10)
    tok = days_frame({"A": 1, "B": 3}, "2026-01-01", 90)
    cur = DC.curate(tok, tok.drop_duplicates().assign(alert=0), "2026-03-31", cfg)
    assert cur.report["user_cap_raised"] and cur.report["effective_user_cap"] == 0.5
    assert cur.report["per_user"]["B"]["training_share"] <= 0.5 + 0.02


@pytest.mark.parametrize("n_new,n_anchor", [(100, 10), (40, 100), (90, 30), (7, 3)])
def test_replay_ratio_is_exactly_75_25(n_new, n_anchor):
    cfg = ContinualConfig(new_ratio=0.75)
    new = random_windows(n_new, L=8, seed=1, user="NEW")
    anc = random_windows(n_anchor, L=8, seed=2, user="OLD").with_source("baseline")
    ds, man = replay.build_dataset(new, anc, cfg)
    assert man["new_windows"] == 3 * man["anchor_windows"] > 0
    assert man["actual_new_ratio"] == 0.75 and (ds.source == "new").sum() * 4 == len(ds) * 3


def test_replay_is_deterministic_and_stratified():
    cfg = ContinualConfig(seed=7)
    new = replay.WindowSet.concat([random_windows(30, L=8, seed=s, user=f"N{s}") for s in range(3)])
    anc = replay.WindowSet.concat([random_windows(20, L=8, seed=10 + s, user=f"A{s}").with_source(src)
                                   for s, src in enumerate(["baseline", "core", "reservoir"])])
    a = replay.build_dataset(new, anc, cfg)[1]; b = replay.build_dataset(new, anc, cfg)[1]
    assert a["hashes"] == b["hashes"] and a["window_ids"] == b["window_ids"]
    assert set(a["anchor_sources"]) == {"baseline", "core", "reservoir"}
    assert max(a["anchor_sources"].values()) - min(a["anchor_sources"].values()) <= 1      # round-robin over strata
    c = replay.build_dataset(new, anc, ContinualConfig(seed=8))[1]
    assert c["hashes"]["dataset"] != a["hashes"]["dataset"]


def test_cycle_one_without_anchors_is_refused():
    with pytest.raises(ValueError, match="anchor"):
        replay.build_dataset(random_windows(10, L=8), replay.WindowSet.empty(), ContinualConfig())


def test_reservoir_has_fixed_capacity_and_is_seeded(tmp_path):
    st = replay.AnchorStore(tmp_path / "a")
    for k in range(5):
        st.update_reservoir(random_windows(30, L=8, seed=k, user=f"C{k}"), capacity=50, seed=3)
    r1 = list(replay.AnchorStore(tmp_path / "a").reservoir().wid)
    st2 = replay.AnchorStore(tmp_path / "b")
    for k in range(5):
        st2.update_reservoir(random_windows(30, L=8, seed=k, user=f"C{k}"), capacity=50, seed=3)
    assert len(r1) == 50 and r1 == list(st2.reservoir().wid)
    assert len({w.split("|")[0] for w in r1}) > 1                                   # older cycles survive


def test_baseline_is_frozen_once_stored(tmp_path):
    st = replay.AnchorStore(tmp_path)
    assert st.add_baselines({"A": random_windows(5, L=8, user="A")}) == ["A"]
    assert st.add_baselines({"A": random_windows(9, L=8, user="A", seed=4)}) == []
    assert len(st.baseline()) == 5


def test_no_code_path_reads_cert_data():
    """Static check: behavior_agent/continual never reads CERT data, CERT-fitted scales or the simulator's CERT reference."""
    banned = [r"r6\.2", r"r6_2", r"cert_file_reference", r"behavior_agent\.simulate", r"from behavior_agent import simulate", r"scales\.npz",
              r"user_context", r"qgrid_fit", r"alert_thresholds", r"insider-threat-soc", r"answers[/\\]", r"LABEL_FILES", r"\.z\[", r"BehaviorScorer\("]
    hits = []
    for p in sorted(PKG.glob("*.py")):
        src = p.read_text(encoding="utf-8")
        code = re.sub(r'"""[\s\S]*?"""', "", src)                                 # docstrings may NAME what is not read
        code = "\n".join(l.split("#", 1)[0] for l in code.splitlines())
        hits += [f"{p.name}: {b}" for b in banned if re.search(b, code)]
    assert not hits, hits
