"""Tokens and windows of the model, and the reconstruction errors of a (base or adapted) FusionDenoiser.

Everything here re-uses the model package's own functions (inference.py is imported, never edited): order_tokens,
tie_rank, build_stream, build_windows, FusionDenoiser, token_errors. The token order, time features, windows and errors are
therefore exactly those of BehaviorScorer (tests/test_continual_lora.py checks the errors against behavior_agent.model_errors).

Two deliberate differences with BehaviorScorer:
  * every employee is an UNKNOWN user for the model (uid 1, profile [1, 1, 1, 1]) - what BehaviorScorer does for anyone who is
    not one of its CERT users. This package never reads user_context.csv or scales.npz (both describe CERT users);
  * windows are batched when they have the same length (no padding, so the numbers do not change).

Input contract: the frozen preprocessing (behavior_agent/preprocess, fusion.build_all) and config.json's scaler. They were fitted
when model.pt was trained and are part of the frozen model; no CERT event is read by this package."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from behavior_agent import artifacts
from behavior_agent.preprocess import fusion

ROLE_CODE = {"normal": 0, "malicious": 1, "attack_context": 2, "unknown": 0}


def inference():
    return fusion.inference_module()


def model_config() -> dict:
    return json.loads((artifacts.MODEL_DIR / "config.json").read_text(encoding="utf-8"))


def model_file() -> Path:
    return artifacts.MODEL_DIR / "model.pt"


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_base_model(device: str = "cpu") -> torch.nn.Module:
    """The frozen model: the package's FusionDenoiser + config.json model_args + model.pt (read only)."""
    cfg = model_config()
    m = inference().FusionDenoiser(**cfg["model_args"]).to(device)
    m.load_state_dict(torch.load(model_file(), map_location=device))
    m.eval()
    return m


# ------------------------------------------------------------------ token table (one row per model token, scorer order)
@dataclass
class TokenTable:
    tokens: pd.DataFrame          # module, event_id, user, timestamp, day (scorer order)
    X: np.ndarray                 # (n, f_max) float16, scaled exactly like BehaviorScorer._matrix
    mod: np.ndarray               # (n,) int8
    tf: np.ndarray                # (n, 8) float32 time features
    timed: np.ndarray             # (n,) float32
    ucode: np.ndarray             # (n,) user code (continuous stream per user)

    def __len__(self):
        return len(self.tokens)


def _matrix(ev: pd.DataFrame, cfg: dict) -> np.ndarray:
    X = np.zeros((len(ev), cfg["f_max"]), np.float32)
    for k, m in enumerate(cfg["modules"]):
        w = (ev["module"] == m).to_numpy()
        if not w.any():
            continue
        sc = cfg["scaler"][m]; cols = sc["features"]; miss = [c for c in cols if c not in ev.columns]
        if miss:
            raise ValueError(f"{m}: missing input columns {miss[:5]}")
        v = np.nan_to_num(ev.loc[w, cols].to_numpy(np.float32))
        X[w, :len(cols)] = np.clip((v - np.array(sc["mean"], np.float32)) / np.array(sc["std"], np.float32), -8, 8)
    return X.astype(np.float16)


def token_table(events: pd.DataFrame) -> TokenTable:
    """Event table of fusion.build_all -> tokens in the scorer's order (same code as BehaviorScorer.score)."""
    inf, cfg = inference(), model_config()
    mods = cfg["modules"]
    ev = events.copy().reset_index(drop=True)
    ev["user"] = ev["user"].astype(str).str.strip().str.split("/").str[-1].str.upper()
    ev = ev[ev["module"].isin(mods)].reset_index(drop=True)
    ts = (pd.to_datetime(ev["timestamp"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    users = np.array(sorted(ev["user"].unique())); ucode = np.searchsorted(users, ev["user"].to_numpy())
    mod = ev["module"].map({m: i for i, m in enumerate(mods)}).to_numpy(np.int8); ts = np.array(ts.to_numpy(np.int64), copy=True)
    um = np.isin(ev["module"].to_numpy(), cfg.get("untimed_modules", [])); ts[um] = ts[um] // 86400 * 86400
    tie = np.zeros(len(ev), np.int64)
    for k in range(len(mods)):
        w = np.flatnonzero(mod == k); tie[w] = inf.tie_rank(ev["event_id"].to_numpy()[w])
    o = inf.order_tokens(ucode, ts, mod, tie); ev, ucode, mod, ts = ev.iloc[o].reset_index(drop=True), ucode[o], mod[o], ts[o]
    timed = (~np.isin(ev["module"].to_numpy(), cfg.get("untimed_modules", []))).astype(np.float32)
    tf = inf.build_stream(ucode, ts, timed)
    X = _matrix(ev, cfg)
    tok = ev[["module", "event_id", "user", "timestamp"]].copy()
    tok["event_id"] = tok["event_id"].astype(str)
    tok["day"] = pd.to_datetime(tok["timestamp"]).dt.strftime("%Y-%m-%d")
    return TokenTable(tok, X, mod, tf.astype(np.float32), timed, ucode)


def load_events(data_dir: str | Path, path_adapter: str | None) -> pd.DataFrame:
    """Data Agent export (CSV folder written by data_agent/export/to_cert_csv.py) -> the model's event table."""
    return fusion.build_all(Path(data_dir), path_adapter=path_adapter)["events"]


# ------------------------------------------------------------------ windows
@dataclass
class WindowSet:
    """Windows of up to max_len consecutive tokens of ONE user's stream (padded to max_len)."""
    x: np.ndarray                 # (W, L, F) float16
    mod: np.ndarray               # (W, L) int8
    tf: np.ndarray                # (W, L, 8) float32
    real: np.ndarray              # (W, L) bool
    own: np.ndarray               # (W, L) bool: the tokens this window scores (each token is owned by one window)
    user: np.ndarray              # (W,) str
    day: np.ndarray               # (W,) str: day of the window's last real token
    wid: np.ndarray               # (W,) str: user + first token time (stable identity)
    source: np.ndarray            # (W,) str: new | baseline | core | reservoir | suite name
    label: np.ndarray | None = None     # (W, L) int8 role code (ROLE_CODE), suites only
    scen: np.ndarray | None = None      # (W, L) int16 index into scen_names, suites only (-1 = none)
    scen_names: list = field(default_factory=list)
    tok_index: np.ndarray | None = None  # (W, L) int64 row of the TokenTable (-1 = padding); not saved

    def __len__(self):
        return len(self.user)

    def subset(self, idx) -> "WindowSet":
        idx = np.asarray(idx, np.int64)
        g = lambda a: None if a is None else a[idx]
        return WindowSet(self.x[idx], self.mod[idx], self.tf[idx], self.real[idx], self.own[idx], self.user[idx], self.day[idx],
                         self.wid[idx], self.source[idx], g(self.label), g(self.scen), list(self.scen_names), g(self.tok_index))

    def with_source(self, source: str) -> "WindowSet":
        w = self.subset(np.arange(len(self)))
        w.source = np.array([source] * len(w), dtype=object)
        return w

    def dominant_module(self) -> np.ndarray:
        out = np.zeros(len(self), np.int64)
        for i in range(len(self)):
            m = self.mod[i][self.real[i]]
            out[i] = np.bincount(m.astype(np.int64)).argmax() if len(m) else -1
        return out

    def digest(self) -> str:
        h = hashlib.sha256()
        for a in (self.x, self.mod, self.tf, self.real, self.own):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update("|".join(map(str, self.wid)).encode())
        return h.hexdigest()

    def save(self, path: str | Path) -> str:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.label is None else {"label": self.label, "scen": self.scen}
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, x=self.x, mod=self.mod, tf=self.tf, real=self.real, own=self.own,
                            user=self.user.astype(str), day=self.day.astype(str), wid=self.wid.astype(str),
                            source=self.source.astype(str), scen_names=np.array(json.dumps(self.scen_names)), **extra)
        tmp.replace(path)
        return self.digest()

    @staticmethod
    def load(path: str | Path) -> "WindowSet":
        z = np.load(path, allow_pickle=False)
        o = lambda k: z[k].astype(object)
        return WindowSet(z["x"], z["mod"], z["tf"], z["real"], z["own"], o("user"), o("day"), o("wid"), o("source"),
                         z["label"] if "label" in z.files else None, z["scen"] if "scen" in z.files else None,
                         json.loads(str(z["scen_names"])))

    @staticmethod
    def empty() -> "WindowSet":
        cfg = model_config(); L, F = cfg["max_len"], cfg["f_max"]
        e = np.zeros(0, dtype=object)
        return WindowSet(np.zeros((0, L, F), np.float16), np.zeros((0, L), np.int8), np.zeros((0, L, 8), np.float32),
                         np.zeros((0, L), bool), np.zeros((0, L), bool), e, e.copy(), e.copy(), e.copy())

    @staticmethod
    def concat(parts: list["WindowSet"]) -> "WindowSet":
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            return WindowSet.empty()
        lab = all(p.label is not None for p in parts)
        names = sorted({n for p in parts for n in p.scen_names})
        def scen(p):
            if p.scen is None:
                return None
            m = np.array([names.index(n) for n in p.scen_names] + [-1], np.int16)
            return m[np.where(p.scen < 0, len(p.scen_names), p.scen)]
        c = lambda k: np.concatenate([getattr(p, k) for p in parts])
        return WindowSet(c("x"), c("mod"), c("tf"), c("real"), c("own"), c("user"), c("day"), c("wid"), c("source"),
                         c("label") if lab else None, np.concatenate([scen(p) for p in parts]) if lab else None, names)


def windows(table: TokenTable, rows: np.ndarray | None = None, stride: int | None = None, source: str = "new",
            roles: np.ndarray | None = None, scen: np.ndarray | None = None, scen_names: list | None = None,
            own_rows: np.ndarray | None = None) -> WindowSet:
    """Windows over each user's stream restricted to `rows` (default all tokens).
    stride None = max_len (non-overlapping, as the training notebook); config score_stride = scoring windows, each token owned
    by the window where it has the most past (as BehaviorScorer). own_rows: only these rows are marked as owned (scored)."""
    inf, cfg = inference(), model_config()
    L, F = cfg["max_len"], cfg["f_max"]
    rows = np.arange(len(table)) if rows is None else np.sort(np.asarray(rows, np.int64))
    if not len(rows):
        return WindowSet.empty()
    uc = table.ucode[rows]
    st, ln, own_from = inf.build_windows(uc, L, stride or L)
    W = len(st)
    x = np.zeros((W, L, F), np.float16); mod = np.zeros((W, L), np.int8); tf = np.zeros((W, L, 8), np.float32)
    real = np.zeros((W, L), bool); own = np.zeros((W, L), bool); ti = np.full((W, L), -1, np.int64)
    lab = np.zeros((W, L), np.int8) if roles is not None else None
    sc = np.full((W, L), -1, np.int16) if scen is not None else None
    owned = None if own_rows is None else np.isin(rows, own_rows)
    for i in range(W):
        r = rows[st[i]:st[i] + ln[i]]; n = len(r)
        x[i, :n] = table.X[r]; mod[i, :n] = table.mod[r]; tf[i, :n] = table.tf[r]; real[i, :n] = True; ti[i, :n] = r
        own[i, own_from[i]:n] = True
        if owned is not None:
            own[i, :n] &= owned[st[i]:st[i] + ln[i]]
        if lab is not None:
            lab[i, :n] = roles[r]
        if sc is not None:
            sc[i, :n] = scen[r]
    tok = table.tokens
    first = rows[st]; last = rows[st + ln - 1]
    user = tok["user"].to_numpy()[first].astype(object)
    day = tok["day"].to_numpy()[last].astype(object)
    wid = np.array([f"{u}|{t}" for u, t in zip(user, pd.to_datetime(tok["timestamp"].to_numpy()[first]).astype(str))], dtype=object)
    keep = own.any(1) if own_rows is not None else np.ones(W, bool)
    ws = WindowSet(x, mod, tf, real, own, user, day, wid, np.array([source] * W, dtype=object), lab, sc, list(scen_names or []), ti)
    return ws.subset(np.flatnonzero(keep))


# ------------------------------------------------------------------ errors
def _batches(ws: WindowSet, batch: int):
    """Groups of windows with the same number of real tokens (no padding inside a forward pass)."""
    n = ws.real.sum(1)
    for ln in np.unique(n):
        idx = np.flatnonzero(n == ln)
        for s in range(0, len(idx), batch):
            yield idx[s:s + batch], int(ln)


def forward(model, x, mod, tf, real):
    """One forward pass with every employee as the model's unknown user (uid 1, profile 1)."""
    B = x.shape[0]
    cfg = model_config()
    uid = torch.ones(B, dtype=torch.long, device=x.device)
    prof = torch.ones((B, len(cfg["profile_cols"])), dtype=torch.long, device=x.device)
    return model(x, mod, tf, real, uid, prof, torch.zeros((B, 0), device=x.device))


@torch.no_grad()
def window_errors(model, ws: WindowSet, batch: int = 64, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Per-feature squared error (W, L, F) and time error (W, L) of every real token, clean input (no corruption)."""
    inf, cfg = inference(), model_config()
    dims = torch.tensor(cfg["model_args"]["mod_dims"], device=device)
    W, L, F = ws.x.shape
    se_all = np.zeros((W, L, F), np.float32); et_all = np.zeros((W, L), np.float32)
    model.eval()
    for idx, ln in _batches(ws, batch):
        x = torch.as_tensor(ws.x[idx, :ln], dtype=torch.float16, device=device)
        m_ = torch.as_tensor(ws.mod[idx, :ln], dtype=torch.int8, device=device)
        t_ = torch.as_tensor(ws.tf[idx, :ln], dtype=torch.float32, device=device)
        real = torch.ones((len(idx), ln), dtype=torch.bool, device=device)
        xr, tr, _ = forward(model, x, m_, t_, real)
        _, et, se = inf.token_errors(xr, tr, x, t_, m_, real, dims)
        se_all[idx, :ln] = se.cpu().numpy().astype(np.float16).astype(np.float32)     # same rounding as BehaviorScorer
        et_all[idx, :ln] = et.cpu().numpy()
    return se_all, et_all


def table_errors(model, table: TokenTable, rows: np.ndarray | None = None, batch: int = 64) -> dict:
    """Errors of the tokens `rows` (default all), each scored once in its scoring window (BehaviorScorer's windows over the
    user's stream, with the earlier tokens of `rows` as context)."""
    cfg = model_config()
    ws = windows(table, rows, stride=cfg["score_stride"])
    se, et = window_errors(model, ws, batch)
    n = len(table)
    e_dim = np.zeros((n, cfg["f_max"]), np.float32); e_time = np.zeros(n, np.float32); done = np.zeros(n, bool)
    o = ws.own & (ws.tok_index >= 0)
    e_dim[ws.tok_index[o]] = se[o]; e_time[ws.tok_index[o]] = et[o]; done[ws.tok_index[o]] = True
    r = np.flatnonzero(done)
    return {"rows": r, "mod": table.mod[r].astype(np.int64), "timed": table.timed[r], "e_dim": e_dim[r], "e_time": e_time[r]}
