"""The model package's BehaviorScorer, split in two steps so that personal cards can be applied (inference.py unchanged).

BehaviorScorer.score() does, in one go:
  1. errors    the denoiser's reconstruction error of every input of every token (one value per feature, plus the time error)
  2. surprise  each error divided by an error SCALE (per user, module and feature), log1p, mean of the TOP_DIMS largest
               -> surprise; event_risk = percentile of the surprise in its module; alert = surprise >= module threshold

The scale is where "normal for this person" lives. The trained package has one for each of its 4000 CERT users and a module-wide
scale (glob_dim / glob_time) for anyone else, i.e. for every employee of this company. A personal card (behavior_agent/cards.py)
replaces that module-wide scale by one learned from the employee's own clean days, exactly as the training notebook computed
its per-user scales. Step 1 does not depend on the scale, so the errors are computed once, stored, and step 2 can be redone
with any card.

ErrorScorer.errors() + ErrorScorer.surprise() with the package's own scales gives exactly BehaviorScorer.score()
(tests/test_cards.py checks this on real data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from behavior_agent import artifacts
from behavior_agent.preprocess import fusion

_INF = None
_SCORER = None


def inference():
    global _INF
    if _INF is None:
        _INF = fusion.inference_module()
    return _INF


def scorer():
    """One shared ErrorScorer (loading model.pt takes a few seconds)."""
    global _SCORER
    if _SCORER is None:
        _SCORER = make_scorer(str(artifacts.MODEL_DIR))
    return _SCORER


def make_scorer(pkg_dir: str):
    inf = inference()

    class ErrorScorer(inf.BehaviorScorer):
        def _scales(self, adaptive: bool):
            rec = adaptive and "scale_dim_recent" in self.z
            sd, st = (self.z["scale_dim_recent"], self.z["scale_time_recent"]) if rec else (self.z["scale_dim"], self.z["scale_time"])
            qgrid = {m: self.z[f"qgrid_{m}"] if adaptive or f"qgrid_fit_{m}" not in self.z else self.z[f"qgrid_fit_{m}"] for m in self.mods}
            thr = self.cfg["alert_thresholds"] if adaptive else self.cfg.get("alert_thresholds_fit", self.cfg["alert_thresholds"])
            return sd, st, qgrid, thr

        @torch.no_grad()
        def errors(self, events: pd.DataFrame) -> dict:
            """Step 1 of BehaviorScorer.score (same code): tokens in the scorer's order and their raw errors."""
            ev = events.copy().reset_index(drop=True); ev["user"] = ev["user"].astype(str).str.strip().str.split("/").str[-1].str.upper()
            ev = ev[ev["module"].isin(self.mods)].reset_index(drop=True)
            ts = (pd.to_datetime(ev["timestamp"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
            users = np.array(sorted(ev["user"].unique())); ucode = np.searchsorted(users, ev["user"].to_numpy())
            mod = ev["module"].map({m: i for i, m in enumerate(self.mods)}).to_numpy(np.int8); ts = np.array(ts.to_numpy(np.int64), copy=True)
            um = np.isin(ev["module"].to_numpy(), self.cfg.get("untimed_modules", [])); ts[um] = ts[um] // 86400 * 86400
            tie = np.zeros(len(ev), np.int64)
            for k in range(len(self.mods)):
                w = np.flatnonzero(mod == k); tie[w] = inf.tie_rank(ev["event_id"].to_numpy()[w])
            o = inf.order_tokens(ucode, ts, mod, tie); ev, ucode, mod, ts = ev.iloc[o].reset_index(drop=True), ucode[o], mod[o], ts[o]
            timed = (~np.isin(ev["module"].to_numpy(), self.cfg.get("untimed_modules", []))).astype(np.float32)
            tf = inf.build_stream(ucode, ts, timed); seq_start, seq_len, own_from = inf.build_windows(ucode, self.cfg["max_len"], self.cfg["score_stride"])
            X = self._matrix(ev); su = users[ucode[seq_start]]
            uid = np.array([self.uc.get(u, (1, None))[0] for u in su], np.int64)
            prof = np.array([self.uc[u][1] if u in self.uc else [1] * len(self.cfg["profile_cols"]) for u in su], np.int64).reshape(len(su), -1)
            F = self.cfg["f_max"]; ed_all, et_all = np.zeros((len(ev), F), np.float32), np.zeros(len(ev), np.float32)
            for s in range(len(seq_start)):
                r = np.arange(seq_start[s], seq_start[s] + seq_len[s]); T = lambda a, dt: torch.as_tensor(a, dtype=dt, device=self.dev)[None]
                x, m_, t_ = T(X[r], torch.float16), T(mod[r], torch.int8), T(tf[r], torch.float32); real = torch.ones(1, len(r), dtype=torch.bool, device=self.dev)
                xr, tr, _ = self.model(x, m_, t_, real, T(uid[s:s + 1], torch.long)[0], T(prof[s:s + 1], torch.long)[0], torch.zeros((1, 0), device=self.dev))
                ef, et, se = inf.token_errors(xr, tr, x, t_, m_, real, self.dims); o_ = int(own_from[s])
                ed_all[r[o_:]], et_all[r[o_:]] = se[0, o_:].cpu().numpy().astype(np.float16).astype(np.float32), et[0, o_:].cpu().numpy()
            return {"tokens": ev[["module", "event_id", "user", "timestamp"]].copy(), "mod": mod.astype(np.int64), "timed": timed,
                    "e_dim": ed_all, "e_time": et_all}

        def default_scales(self, users: np.ndarray, mod: np.ndarray, adaptive: bool = False) -> tuple[np.ndarray, np.ndarray]:
            """Scale of each token as the package defines it: the CERT user's own, else the module-wide one."""
            sd_all, st_all, _, _ = self._scales(adaptive)
            ui = np.array([self.uix.get(u, -1) for u in users])
            F = self.cfg["f_max"]
            sd = np.where((ui >= 0)[:, None], sd_all[np.maximum(ui, 0), mod, :F], self.gd[mod, :F])
            st = np.where(ui >= 0, st_all[np.maximum(ui, 0), mod], self.gt[mod])
            return sd.astype(np.float32), st.astype(np.float32)

        def surprise(self, mod: np.ndarray, timed: np.ndarray, e_dim: np.ndarray, e_time: np.ndarray,
                     sd: np.ndarray, st: np.ndarray, adaptive: bool = False) -> pd.DataFrame:
            """Step 2 of BehaviorScorer.score (same code), with the given scale of every token (sd: n x f_max, st: n)."""
            _, _, qgrid, thr = self._scales(adaptive)
            dims = np.array(self.cfg["model_args"]["mod_dims"])
            n = len(mod); sur = np.zeros(n, np.float32); topi = np.zeros(n, np.int64)
            for i in range(n):
                k, d = int(mod[i]), int(dims[mod[i]])
                S = np.r_[np.log1p(e_dim[i, :d] / sd[i, :d]), np.log1p(e_time[i] / st[i]) if timed[i] > 0 else -1.0]
                kk = min(self.cfg["top_dims"], d + 1); sur[i] = np.clip(-np.partition(-S, kk - 1)[:kk], 0, None).mean(); topi[i] = int(S.argmax())
            risk = np.zeros(n)
            for k, m in enumerate(self.mods):
                w = mod == k
                if w.any():
                    risk[w] = np.interp(sur[w], qgrid[m], self.levels)
            topn = []
            for i in range(n):
                fn = self.cfg["scaler"][self.mods[int(mod[i])]]["features"]; topn.append("heure" if topi[i] >= len(fn) else fn[topi[i]])
            return pd.DataFrame({"surprise": sur.astype(np.float32), "event_risk": risk.astype(np.float32),
                                 "alert": (sur >= np.array([thr[m] for m in self.mods])[mod]).astype(np.int8), "top_feature": topn})

        def score(self, events, adaptive=None):
            """Same output as BehaviorScorer.score, through the two steps."""
            if adaptive is None:
                adaptive = bool(self.cfg.get("adaptive", {}).get("enabled", False))
            e = self.errors(events)
            sd, st = self.default_scales(e["tokens"]["user"].to_numpy(), e["mod"], adaptive)
            s = self.surprise(e["mod"], e["timed"], e["e_dim"], e["e_time"], sd, st, adaptive)
            return pd.concat([e["tokens"].reset_index(drop=True), s], axis=1)

    return ErrorScorer(pkg_dir)
