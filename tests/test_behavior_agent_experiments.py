"""Experiment machinery: error-based scoring reproduces the frozen model exactly; production day-by-day scoring is reproduced;
the personal baseline follows the notebook formula and never learns from alert days or open alert episodes; metrics are right."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from behavior_agent import scoring
from behavior_agent.experiments import errors as E
from behavior_agent.experiments import metrics as M
from behavior_agent.experiments import run as R
from behavior_agent.preprocess import fusion
from behavior_agent.simulate.build import build


@pytest.fixture(scope="module")
def timeline(tmp_path_factory):
    d = tmp_path_factory.mktemp("sim") / "t"
    build(d, seed=11, attack="S1_leak", attack_day=20, days=35)
    built = fusion.build_all(d / "cert")
    return d, built, pd.read_csv(d / "truth" / "events.csv")


def test_errors_reproduce_original_score(timeline):
    _, built, _ = timeline
    ev = built["events"]
    ref = scoring.scorer().score(ev)
    out, ed, et, mod, timed = E.token_errors(ev)
    res = E.surprise_from_errors(out, ed, et, mod, timed)
    assert (res["event_id"].to_numpy() == ref["event_id"].to_numpy()).all()
    assert np.array_equal(res["surprise"].to_numpy(), ref["surprise"].to_numpy())
    assert np.array_equal(res["alert"].to_numpy(), ref["alert"].to_numpy())
    assert np.array_equal(res["event_risk"].to_numpy(), ref["event_risk"].to_numpy())
    assert (res["top_feature"].to_numpy() == ref["top_feature"].to_numpy()).all()


def test_daily_errors_match_production_incremental_scoring(timeline, tmp_path):
    _, built, _ = timeline
    ev = built["events"]
    st = scoring.ScoreStore(tmp_path / "s.db")
    for d in sorted(pd.to_datetime(ev["timestamp"]).dt.normalize().unique()):
        scoring.score_new(ev, st, str(pd.Timestamp(d).date()))
    prod = st.all_scores().set_index(["module", "event_id"]); st.close()
    mine = R.condition_original(R.daily_errors(ev)).set_index(["module", "event_id"])
    j = mine.join(prod, rsuffix="_p", how="inner")
    assert len(j) == len(ev) == len(prod)
    assert np.allclose(j["surprise"], j["surprise_p"], atol=1e-6) and (j["alert"] == j["alert_p"]).all()


def test_personal_scale_formula(timeline):
    _, built, _ = timeline
    out, ed, et, mod, timed = E.token_errors(built["events"])
    S = scoring.scorer()
    sd0, st0, n0 = E.personal_scale(ed[:0], et[:0], mod[:0], timed[:0])
    assert (n0 == 0).all() and np.allclose(sd0, S.gd) and np.allclose(st0, S.gt)      # no history -> the module scale
    # with no personal history the personal condition equals the original one
    a = E.surprise_from_errors(out, ed, et, mod, timed)
    b = E.surprise_from_errors(out, ed, et, mod, timed, personal={"USER": (sd0, st0)})
    assert np.allclose(a["surprise"], b["surprise"])
    k = int(np.bincount(mod).argmax()); w = mod == k; d = S.cfg["model_args"]["mod_dims"][k]
    sd, _, n = E.personal_scale(ed[w], et[w], mod[w], timed[w])
    expect = (ed[w][:, :d].astype(np.float64).sum(0) + E.USER_SHRINK * S.gd[k, :d]) / (w.sum() + E.USER_SHRINK)
    assert n[k] == w.sum() and np.allclose(sd[k, :d], expect, rtol=1e-5)


def test_personal_baseline_never_learns_from_alert_days_or_open_episodes(timeline):
    _, built, _ = timeline
    err = R.daily_errors(built["events"])
    orig = R.condition_original(err)
    pers, info = R.condition_personal(err, orig)
    base = np.zeros(len(pers), bool); base[info["baseline_rows"]] = True
    day = pd.to_datetime(pers["timestamp"]).dt.normalize()
    alert_day = (pers["alert"].astype(bool) | orig["alert"].astype(bool)).groupby(day).transform("any")
    assert not (base & alert_day.to_numpy()).any()                             # no token of an alert day in the baseline
    days = sorted(day.unique()); ad = set(day[alert_day.to_numpy()])
    for i, d in enumerate(days[1:], 1):                                       # first clean day after an alert day: frozen
        if days[i - 1] in ad and d not in ad:
            assert not base[(day == d).to_numpy()].any()
    # baseline grows causally: tokens of day d were scored with a baseline from earlier days only
    assert (pers.groupby(day)["baseline_tokens"].first().diff().fillna(0) >= 0).all()
    assert info["days"] == info["days_in_baseline"] + info["days_excluded_alert"] + info["days_frozen_after_episode"]


def test_token_and_event_level_truth(timeline):
    _, built, truth = timeline
    tt = R.token_truth(built, truth)
    one = tt[~tt["module"].isin(["http", "volume"])]
    roles = dict(zip(truth["event_id"], truth["role"]))
    assert (one["role"] == one["event_id"].map(roles)).all() and (one["role"] != "unknown").all()
    h = tt[tt["module"] == "http"]; src = dict(zip(built["modules"]["http"]["event_id"], built["modules"]["http"]["source_ids"]))
    for r in h.itertuples():
        rs = {roles[i] for i in src[r.event_id]}
        assert r.role == ("malicious" if "malicious" in rs else "attack_context" if "attack_context" in rs else "normal")
        assert r.mixed == (len(rs) > 1)
    assert sum(len(v) for v in src.values()) == (truth["modality"] == "http").sum()   # every request in exactly one token


def test_metrics_against_brute_force():
    rng = np.random.default_rng(0); y = rng.integers(0, 2, 300); s = rng.normal(size=300) + y * 0.8; s[:20] = 0.5   # ties
    p, n = s[y == 1], s[y == 0]
    brute = ((p[:, None] > n).sum() + 0.5 * (p[:, None] == n).sum()) / (len(p) * len(n))
    assert abs(M.roc_auc(y, s) - brute) < 1e-12
    assert M.roc_auc([1, 1], [0.1, 0.2]) is None and M.average_precision([0, 0], [1, 2]) is None
    assert M.average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) == pytest.approx((1 / 1 + 2 / 3) / 2)
    df = pd.DataFrame({"role": ["malicious", "attack_context", "normal", "normal"], "alert": [1, 1, 1, 0], "surprise": [5, 4, 3, 1]})
    a = M.binary(df, "action"); c = M.binary(df, "cert")
    assert (a["n"], a["tp"], a["fp"], a["positives"]) == (3, 1, 1, 1)           # attack_context left out of the action view
    assert (c["n"], c["tp"], c["fp"], c["positives"]) == (4, 2, 1, 2)
