"""Reconstruction errors of the frozen Fusion model, and surprise computed from them with a chosen error scale.

`token_errors()` follows BehaviorScorer.score (inference.py, unchanged) line by line up to the per-token error vectors;
`surprise_from_errors()` is the rest of score(). With the scales of scales.npz the two together reproduce score() exactly
(tests/test_behavior_agent_experiments.py::test_errors_reproduce_original_score). Nothing here writes to the model package.

Personal error scale (experiment C): the training notebook (fusion-mel-sequences.ipynb, cell 13) gives each CERT user
    SC_D[u] = (sum of u's fit-period errors + USER_SHRINK * g_fit) / (n_u + USER_SHRINK) * C,   USER_SHRINK = 50
and every unknown user the module scale G_D = g_fit * C. scales.npz stores G_D but not g_fit or C separately, so for USER
    SC_D[USER] = (sum of USER's baseline errors + 50 * G_D) / (n + 50)
i.e. the same shrinkage toward the module scale, with C applied to the prior part only. C corrects in-sample fit-period
errors toward out-of-sample calibration errors; USER's errors are always out-of-sample, so they are not rescaled."""
from __future__ import annotations

import numpy as np
import pandas as pd
from behavior_agent import scoring

USER_SHRINK = 50          # fusion notebook constant (weight of the module scale, in events)


def token_errors(events: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """-> (out frame in score() order, per-dimension errors ed (N, f_max), time errors et (N,), module index, timed flag).
    Step 1 of BehaviorScorer.score, now shared with production scoring (behavior_agent/model_errors.py)."""
    e = scoring.scorer().errors(events)
    return e["tokens"], e["e_dim"], e["e_time"], e["mod"].astype(np.int8), e["timed"]


def surprise_from_errors(out: pd.DataFrame, ed: np.ndarray, et: np.ndarray, mod: np.ndarray, timed: np.ndarray,
                         personal: dict | None = None) -> pd.DataFrame:
    """score() post-processing. personal = {user: (scale_dim (6, f_max), scale_time (6,))} overrides the scale of that user;
    every other user keeps the scales.npz rule (own CERT scale if known, module scale otherwise). Thresholds, quantile grids
    and the alert rule are the original ones (alert_thresholds_fit, qgrid_fit, adaptive off)."""
    S = scoring.scorer(); z = S.z
    sd_all, st_all = z["scale_dim"], z["scale_time"]
    dims = np.array(S.cfg["model_args"]["mod_dims"]); users = out["user"].to_numpy()
    sur = np.zeros(len(out), np.float32); topi = np.zeros(len(out), np.int64)
    for i in range(len(out)):
        k, d, u = int(mod[i]), int(dims[mod[i]]), users[i]
        if personal and u in personal:
            sd, st = personal[u][0][k, :d], personal[u][1][k]
        elif u in S.uix:
            sd, st = sd_all[S.uix[u], k, :d], st_all[S.uix[u], k]
        else:
            sd, st = S.gd[k, :d], S.gt[k]
        Sv = np.r_[np.log1p(ed[i, :d] / sd), np.log1p(et[i] / st) if timed[i] > 0 else -1.0]
        kk = min(S.cfg["top_dims"], d + 1); sur[i] = np.clip(-np.partition(-Sv, kk - 1)[:kk], 0, None).mean(); topi[i] = int(Sv.argmax())
    thr = S.cfg.get("alert_thresholds_fit", S.cfg["alert_thresholds"])
    qg = {m: z[f"qgrid_fit_{m}"] if f"qgrid_fit_{m}" in z else z[f"qgrid_{m}"] for m in S.mods}
    risk = np.zeros(len(out))
    for k, m in enumerate(S.mods):
        w = mod == k
        if w.any():
            risk[w] = np.interp(sur[w], qg[m], S.levels)
    res = out.copy()
    res["surprise"], res["event_risk"] = sur, risk.astype(np.float32)
    res["alert"] = (sur >= np.array([thr[m] for m in S.mods])[mod]).astype(np.int8)
    res["top_feature"] = ["heure" if topi[i] >= len(S.cfg["scaler"][S.mods[int(mod[i])]]["features"])
                          else S.cfg["scaler"][S.mods[int(mod[i])]]["features"][topi[i]] for i in range(len(out))]
    return res


def personal_scale(ed: np.ndarray, et: np.ndarray, mod: np.ndarray, timed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Notebook shrinkage scale from baseline tokens (rows given) -> (scale_dim (6, f_max), scale_time (6,), n per module)."""
    S = scoring.scorer(); G_D, G_T = S.gd.astype(np.float64), S.gt.astype(np.float64)
    M = len(S.mods); sd = G_D.copy(); st = G_T.copy(); n = np.zeros(M, np.int64)
    for k in range(M):
        w = mod == k; n[k] = int(w.sum())
        if n[k]:
            sd[k] = (ed[w].astype(np.float64).sum(0) + USER_SHRINK * G_D[k]) / (n[k] + USER_SHRINK)
        wt = w & (timed > 0)
        if wt.any():
            st[k] = (et[wt].astype(np.float64).sum() + USER_SHRINK * G_T[k]) / (int(wt.sum()) + USER_SHRINK)
    return sd.astype(np.float32), st.astype(np.float32), n
