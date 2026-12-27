"""Personal cards and the two-step scorer (behavior_agent/model_errors.py, behavior_agent/cards.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from behavior_agent import artifacts, cards, history, scoring
from behavior_agent.employees import registry
from behavior_agent.preprocess import fusion

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pipeline" / "unified"


@pytest.fixture(scope="module")
def S():
    return scoring.scorer()


@pytest.mark.skipif(not (DATA / "logon.csv").exists(), reason="run `python -m behavior_agent.pipeline run --no-llm` first")
def test_two_steps_reproduce_the_original_scorer_exactly(S):
    ev = fusion.build_all(DATA, path_adapter="path_adapter_v1")["events"]
    ev = ev[ev["user"].isin(sorted(ev["user"].unique())[:2])]
    ref = fusion.inference_module().BehaviorScorer(str(artifacts.MODEL_DIR)).score(ev)
    new = S.score(ev)
    assert (ref["event_id"].to_numpy() == new["event_id"].to_numpy()).all()
    assert np.array_equal(ref["surprise"].to_numpy(), new["surprise"].to_numpy())
    assert np.array_equal(ref["alert"].to_numpy(), new["alert"].to_numpy())
    assert (ref["top_feature"].to_numpy() == new["top_feature"].to_numpy()).all()


def synthetic(S, users=("ALICE",), days=60, factor=2.0, per_day=4, module="email"):
    """Tokens of one module for each user, every day, with errors = factor x the module-wide scale (factor: number or
    {user: number})."""
    k = S.mods.index(module); d = S.cfg["model_args"]["mod_dims"][k]; F = S.cfg["f_max"]
    rows, ed, et = [], [], []
    start = pd.Timestamp("2026-01-01 10:00")
    for u in users:
        for day in range(days):
            for j in range(per_day):
                rows.append({"module": module, "event_id": f"{u}-{day}-{j}", "user": u, "timestamp": start + pd.Timedelta(days=day, minutes=j)})
                f = factor[u] if isinstance(factor, dict) else factor
                e = np.zeros(F, np.float32); e[:d] = f * S.gd[k, :d]; ed.append(e); et.append(f * S.gt[k])
    sc = pd.DataFrame(rows).sort_values(["user", "timestamp"]).reset_index(drop=True)
    order = {r["event_id"]: i for i, r in enumerate(rows)}
    idx = [order[e] for e in sc["event_id"]]
    err = {"module": list(sc["module"]), "event_id": list(sc["event_id"]), "mod": np.full(len(sc), k), "timed": np.ones(len(sc), np.float32),
           "e_dim": np.array(ed)[idx], "e_time": np.array(et, np.float32)[idx]}
    base = S.surprise(err["mod"], err["timed"], err["e_dim"], err["e_time"], *S.default_scales(sc["user"].to_numpy(), err["mod"]))
    for c in base.columns:
        sc[c] = base[c].to_numpy()
    return sc, err


def first_seen(sc):
    return history.first_seen(sc.assign(module="email"))


def test_no_personal_card_means_no_score(S):
    sc, err = synthetic(S, days=20)
    p, cs = cards.compute(sc, err, registry(["ALICE"], set()), first_seen(sc), S)
    early = p[p["day"] < "2026-01-15"]                         # inside the 14-day quarantine: nothing learnt yet
    assert (early["card_source"] == "start scale").all()
    assert (~early["scored"]).all() and early["surprise"].isna().all() and early["base_surprise"].isna().all()
    assert (early["alert"] == 0).all() and (early["base_alert"] == 0).all() and not early["provisional"].any()
    late = p[p["day"] >= "2026-01-16"]                         # first clean day learnt -> scored from then on
    assert late["scored"].all() and late["surprise"].notna().all()
    assert cards.has_card(cs["ALICE"]["clean_days_used"]) and not cards.has_card(0) and not cards.has_card(None)


def test_card_moves_toward_the_employees_own_errors_after_the_quarantine(S):
    sc, err = synthetic(S, days=60, factor=2.0)
    p, c = cards.compute(sc, err, registry(["ALICE"], set()), first_seen(sc), S)
    late = p[p["day"] >= "2026-02-20"]
    assert (late["card_source"] == "personal").all()
    assert late["surprise"].mean() < late["base_surprise"].mean()             # what is normal for ALICE surprises less
    m = c["ALICE"]["modules"]["email"]
    assert m["own_events"] > 0 and 1.0 < m["scale_vs_start"] <= 2.0 and c["ALICE"]["clean_days_used"] > 0
    first_personal = pd.Timestamp(p.loc[p["card_source"] == "personal", "day"].min())
    assert first_personal >= pd.Timestamp("2026-01-01") + pd.Timedelta(days=cards.QUARANTINE_DAYS)


UNCLEAN = 1000.0          # errors 1000x the start scale: firm model alerts every day, so no day is clean


def test_days_with_firm_model_alerts_are_never_learnt(S):
    sc, err = synthetic(S, days=40, factor=UNCLEAN)
    p, c = cards.compute(sc, err, registry(["ALICE"], set()), first_seen(sc), S)
    # every day has a firm alert inside (internal scores) -> no clean day -> no card -> never scored (the no-card rule)
    assert (p["card_source"] == "start scale").all() and not p["clean_day"].any()
    assert not p["scored"].any() and (p["alert"] == 0).all()
    assert c["ALICE"]["modules"]["email"]["own_events"] == 0


def test_errors_are_clipped(S):
    sc, err = synthetic(S, days=40, factor=1.0)
    err["e_dim"] = err["e_dim"] * 1000                         # absurd errors: each one is capped at 10x the start scale
    err["e_time"] = err["e_time"] * 1000
    p, c = cards.compute(sc, err, registry(["ALICE"], set()), first_seen(sc), S)
    assert c["ALICE"]["modules"]["email"]["scale_vs_start"] <= cards.ADAPT_CLIP + 1e-6


def test_simulated_colleagues_never_calibrate_a_real_employee(S):
    sc, err = synthetic(S, users=("ALICE", "SIM1"), days=40, factor={"ALICE": UNCLEAN, "SIM1": 3.0})
    reg = registry(["ALICE", "SIM1"], {"SIM1"})
    p, c = cards.compute(sc, err, reg, first_seen(sc), S)
    assert c["ALICE"]["modules"]["email"]["group_events"] == 0          # SIM1 is simulated: not in ALICE's group
    assert c["SIM1"]["modules"]["email"]["own_events"] > 0


def test_real_colleagues_give_a_new_employee_a_group_start(S):
    sc, err = synthetic(S, users=("ALICE", "BOB"), days=40, factor={"ALICE": 2.0, "BOB": UNCLEAN})   # no clean day for BOB
    p, c = cards.compute(sc, err, registry(["ALICE", "BOB"], set()), first_seen(sc), S)
    assert c["BOB"]["modules"]["email"]["own_events"] == 0 and c["BOB"]["modules"]["email"]["group_events"] > 0
    assert (p.loc[(p["user"] == "BOB") & (p["day"] >= "2026-02-01"), "card_source"] == "group").all()


def test_misaligned_errors_are_refused(S):
    sc, err = synthetic(S, days=5)
    err["event_id"] = list(reversed(err["event_id"]))
    with pytest.raises(ValueError):
        cards.compute(sc, err, registry(["ALICE"], set()), first_seen(sc), S)


def test_score_store_keeps_errors_and_rescores_an_old_store(tmp_path, S):
    import sqlite3
    db = tmp_path / "scores.db"
    con = sqlite3.connect(db)
    con.executescript(scoring.SCHEMA.split("CREATE TABLE IF NOT EXISTS errors")[0])
    con.execute("INSERT INTO scores VALUES('email','x','U','2026-01-01T10:00:00','2026-01-01',1,0.5,0,'f',0,'t','r')"); con.commit(); con.close()
    st = scoring.ScoreStore(db)
    assert st.rescored_for_errors and st.scored_keys() == set()
    st.close()


def test_employee_registry(tmp_path):
    (tmp_path / "e.json").write_text('{"alice": {"group": "it"}, "EMP009": {"origin": "real"}, "BOB": {"origin": "simulated"}}')
    r = registry(["ALICE", "EMP009", "BOB", "SYNTH01", "CAROL"], {"EMP009"}, tmp_path / "e.json")
    assert r["ALICE"] == {"origin": "real", "group": "it"}
    assert r["EMP009"]["origin"] == "simulated"                 # has generator labels: never real, whatever the file says
    assert r["BOB"]["origin"] == "simulated" and r["SYNTH01"]["origin"] == "simulated"
    assert r["CAROL"] == {"origin": "real", "group": "company"}


def test_card_given_to_the_llm_does_not_reveal_the_employee_origin(S):
    sc, err = synthetic(S, users=("ALICE", "SIM1"), days=20)
    _, c = cards.compute(sc, err, registry(["ALICE", "SIM1"], {"SIM1"}), first_seen(sc), S)
    import json
    for u in ("ALICE", "SIM1"):
        txt = json.dumps(c[u]).lower()
        assert "simulated" not in txt and "origin" not in txt and "real" not in txt
