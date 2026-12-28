"""CYBERIA Behavior Agent : score des événements par le Transformer de fusion (denoising)."""

import json
from pathlib import Path
import numpy as np, pandas as pd, torch

import numpy as np
def order_tokens(ucode, ts, mod, loc):
    day = ts // 86400
    return np.lexsort((loc, mod, ts, day, ucode))
def build_stream(ucode, ts, timed):
    # entrées triées par (utilisateur, heure) : un flux continu par utilisateur, sans coupure de jour.
    # 8 features de temps par événement : heure (sin, cos), écart avec l'événement précédent DE L'UTILISATEUR (même la veille), a un précédent, a une heure, jour de la semaine (sin, cos, week-end)
    n = len(ts); first = np.r_[True, ucode[1:] != ucode[:-1]] if n else np.zeros(0, bool)
    gap = np.where(first, 0, ts - np.r_[ts[:1], ts[:-1]]).clip(min=0); tod = (ts % 86400) / 86400.0; dow = (ts // 86400 + 3) % 7
    return np.column_stack([np.sin(2 * np.pi * tod) * timed, np.cos(2 * np.pi * tod) * timed, np.log1p(gap) / 10.0, (~first).astype(np.float32), timed,
                            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), (dow >= 5).astype(np.float32)]).astype(np.float32)
def build_windows(ucode, max_len, stride):
    # fenêtres de max_len événements consécutifs dans le flux de chaque utilisateur, décalées de stride ;
    # chaque événement est « possédé » par une seule fenêtre : la première possède tout, les suivantes leurs `stride` derniers événements
    n = len(ucode); first = np.r_[True, ucode[1:] != ucode[:-1]] if n else np.zeros(0, bool); us = np.flatnonzero(first); ue = np.r_[us[1:], n]; L = ue - us
    W = 1 + np.ceil(np.maximum(L - max_len, 0) / stride).astype(np.int64); uw = np.repeat(np.arange(len(us)), W); wi = np.arange(int(W.sum())) - np.repeat(np.cumsum(W) - W, W)
    st = us[uw] + wi * stride; ln = np.minimum(max_len, ue[uw] - st); own = np.where(wi == 0, 0, max_len - stride)
    return st.astype(np.int64), ln.astype(np.int64), own.astype(np.int64)
def day_index(ucode, ts):
    # jour du calendrier : SEULEMENT pour les rapports (score par jour, blocs), pas pour le modèle
    day = ts // 86400; new = np.r_[True, (ucode[1:] != ucode[:-1]) | (day[1:] != day[:-1])] if len(ts) else np.zeros(0, bool)
    return np.cumsum(new) - 1, np.flatnonzero(new)
def build_sequences(ucode, ts, mod, max_len, timed):
    # entrées déjà triées -> jour, position dans le jour, séquences (début, longueur) et les 5 features de temps de chaque jeton
    n = len(ts); day = ts // 86400
    new_day = np.r_[True, (ucode[1:] != ucode[:-1]) | (day[1:] != day[:-1])] if n else np.zeros(0, bool)
    day_id = np.cumsum(new_day) - 1; day_start = np.flatnonzero(new_day)
    pos = np.arange(n) - day_start[day_id]
    new_seq = new_day | ((pos % max_len) == 0)
    seq_start = np.flatnonzero(new_seq); seq_len = np.diff(np.r_[seq_start, n])
    gap = np.where(pos > 0, ts - np.r_[ts[:1], ts[:-1]], 0).clip(min=0)
    tod = (ts % 86400) / 86400.0
    tf = np.column_stack([np.sin(2 * np.pi * tod) * timed, np.cos(2 * np.pi * tod) * timed, np.log1p(gap) / 10.0, (pos > 0).astype(np.float32), timed]).astype(np.float32)
    return day_id, day_start, pos, seq_start, seq_len, tf
def hourly_features(sums, maxs, n):
    # jeton HTTP agrégé par (utilisateur, heure) : moyenne de chaque feature, maximum des features 0/1, log(1 + nombre d'événements)
    n = np.asarray(n, np.float64)[:, None]
    return np.column_stack([np.asarray(sums) / np.maximum(n, 1), np.asarray(maxs), np.log1p(n)]).astype(np.float32)
def tie_rank(eid):
    r = np.empty(len(eid), np.int64); r[np.argsort(np.asarray(eid).astype(str), kind="stable")] = np.arange(len(eid)); return r
def volume_features(C, roll_days):
    # C : (utilisateurs, jours consécutifs, k) nombres d'événements par jour -> (U, D, 2k) : log1p(jour) et log((jour + 1) / (moyenne des roll_days jours précédents + 1))
    C = np.asarray(C, np.float64); cs = np.concatenate([np.zeros_like(C[:, :1]), np.cumsum(C, 1)], 1); i = np.arange(C.shape[1]); lo = np.maximum(i - roll_days, 0)
    prev = (cs[:, i] - cs[:, lo]) / roll_days
    return np.concatenate([np.log1p(C), np.log((C + 1) / (prev + 1))], 2).astype(np.float32)
def day_context(day):
    dow = (day + 3) % 7                                   # 1970-01-01 = jeudi -> lundi = 0
    return np.column_stack([np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), (dow >= 5).astype(np.float32)]).astype(np.float32)

import math, torch, torch.nn as nn
def sinusoid(max_len, d):
    p = torch.arange(max_len).float()[:, None]; i = torch.arange(0, d, 2).float()[None, :]; a = p / (10000 ** (i / d))
    pe = torch.zeros(max_len, d); pe[:, 0::2], pe[:, 1::2] = torch.sin(a), torch.cos(a); return pe

class FusionDenoiser(nn.Module):
    # un jeton par événement ; chaque module a sa propre projection d'entrée et sa propre tête de reconstruction
    def __init__(self, mod_dims, f_max, n_users, prof_vocab, d_model=128, n_layers=4, n_heads=8, ffn=256, bottleneck=32, dropout=0.1, ctx_emb=16, max_len=128, user_dropout=0.2):
        super().__init__()
        self.mod_dims, self.f_max, self.user_dropout = list(mod_dims), f_max, user_dropout
        self.inp = nn.ModuleList([nn.Linear(d, d_model) for d in mod_dims])
        self.mod_emb = nn.Embedding(len(mod_dims), d_model)
        self.time_proj = nn.Linear(8, d_model)
        self.user_emb = nn.Embedding(n_users, ctx_emb, padding_idx=0)
        self.prof_emb = nn.ModuleList([nn.Embedding(v, ctx_emb, padding_idx=0) for v in prof_vocab])
        self.ctx_proj = nn.Linear(ctx_emb * (1 + len(prof_vocab)), d_model)      # v4 : le jour de la semaine est porté par chaque événement
        self.register_buffer("pe", sinusoid(max_len, d_model), persistent=False)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ffn, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.bott = nn.Sequential(nn.Linear(d_model, bottleneck), nn.GELU(), nn.Dropout(dropout), nn.Linear(bottleneck, d_model))
        self.out = nn.ModuleList([nn.Linear(d_model, d) for d in mod_dims]); self.time_head = nn.Linear(d_model, 2)
    def forward(self, x, mod, tf, real, uid, prof, dctx):
        B, L, _ = x.shape; h = x.new_zeros(B, L, self.mod_emb.embedding_dim, dtype=torch.float32)
        for k, d in enumerate(self.mod_dims):
            mk = (mod == k) & real
            if mk.any(): h[mk] = self.inp[k](x[mk][:, :d].float()).float()
        if self.training and self.user_dropout > 0:
            uid = torch.where(torch.rand(uid.shape, device=uid.device) < self.user_dropout, torch.ones_like(uid), uid)
        ctx = self.ctx_proj(torch.cat([self.user_emb(uid)] + [e(prof[:, j]) for j, e in enumerate(self.prof_emb)], -1))
        h = h + self.mod_emb(mod.long()) + self.time_proj(tf) + ctx[:, None, :] + self.pe[:L]
        h = self.enc(h, src_key_padding_mask=~real); z = self.bott(h)
        xr = h.new_zeros(B, L, self.f_max, dtype=torch.float32)
        for k, d in enumerate(self.mod_dims):
            mk = (mod == k) & real
            if mk.any(): xr[mk, :d] = self.out[k](z[mk]).float()
        return xr, self.time_head(z).float(), h

def token_errors(xr, tr, x, tf, mod, real, dims_t):
    # erreur de reconstruction de chaque jeton : features (moyenne sur les colonnes du module) et heure (sin, cos)
    dm = torch.arange(x.size(-1), device=x.device)[None, None, :] < dims_t[mod.long()][..., None]
    se = ((xr - x.float()) ** 2) * dm
    e_feat = se.sum(-1) / dims_t[mod.long()].float() * real
    e_time = ((tr - tf[..., :2]) ** 2).sum(-1) * tf[..., 4] * real
    return e_feat, e_time, se


def aggregate_http_hourly(http_events, cfg):
    # pour le Data Agent : événements HTTP du preprocessing -> jetons (utilisateur, heure) identiques à l'entraînement
    h = cfg["http_hourly"]; cols, bcols = h["columns"], h["binary_columns"]; ev = http_events.copy()
    ev["_t"] = (pd.to_datetime(ev["timestamp"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s"); ev["_h"] = ev["_t"] // 3600; ev["_n"] = 1
    g = ev.groupby(["user", "_h"], sort=False); S = g[cols].sum(); M = g[bcols].max() if bcols else pd.DataFrame(index=S.index); n = g["_n"].sum(); t = g["_t"].min()
    F = hourly_features(S.to_numpy(np.float64), M.to_numpy(np.float64), n.to_numpy())
    out = pd.DataFrame(F, columns=[f"{c}_mean" for c in cols] + [f"{c}_max" for c in bcols] + ["n_events_log1p"])
    out.insert(0, "event_id", ["http_" + str(u) + "_" + str(hh) for u, hh in S.index]); out.insert(0, "timestamp", pd.to_datetime(t.to_numpy(), unit="s"))
    out.insert(0, "user", [u for u, _ in S.index]); out.insert(0, "module", "http"); return out

def volume_tokens(daily_counts, cfg):
    # pour le Data Agent : nombres d'événements par (utilisateur, jour) -> jetons « volume du jour » identiques à l'entraînement.
    # daily_counts : DataFrame user, date + une colonne par nom de cfg["volume"]["columns"] (3e élément), avec AU MOINS les roll_days jours précédents.
    v = cfg["volume"]; cols = [n for _, _, n in v["columns"]]; dc = daily_counts.copy(); dc["date"] = pd.to_datetime(dc["date"]).dt.normalize()
    out = []
    for u, g in dc.groupby("user"):
        days = pd.date_range(g["date"].min(), g["date"].max()); C = g.set_index("date")[cols].reindex(days).fillna(0).to_numpy(np.float64)[None]
        F = volume_features(C, v["roll_days"])[0]; act = C[0][:, [i for i, (_, j, _) in enumerate(v["columns"]) if j is None]].sum(1) > 0
        df = pd.DataFrame(F[act], columns=v["features"]); df.insert(0, "event_id", ["volume_" + str(u) + "_" + d.strftime("%Y%m%d") for d in days[act]])
        df.insert(0, "timestamp", days[act]); df.insert(0, "user", u); df.insert(0, "module", "volume"); out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

class BehaviorScorer:
    # score(events) -> une ligne par événement : surprise, event_risk (percentile dans son module), alert, top_feature.
    # events : DataFrame avec module, user, timestamp, event_id et les colonnes de features du module (config.json > input_contract).
    # v4 : donner, pour chaque utilisateur, ses événements à noter PRÉCÉDÉS de son historique récent (au moins max_len - 1 événements, tous modules) :
    # le modèle lit un flux continu sans coupure de jour ; les premiers événements donnés servent de contexte (moins de passé devant eux).
    def __init__(self, pkg_dir=".", device="cpu"):
        p = Path(pkg_dir); self.cfg = json.load(open(p / "config.json")); self.dev = torch.device(device)
        self.mods = self.cfg["modules"]; a = self.cfg["model_args"]
        self.model = FusionDenoiser(**a).to(self.dev); self.model.load_state_dict(torch.load(p / "model.pt", map_location=self.dev)); self.model.eval()
        uc = pd.read_csv(p / "user_context.csv"); self.uc = {r.user: (int(r.uid), [int(getattr(r, c)) for c in self.cfg["profile_cols"]]) for r in uc.itertuples()}
        z = np.load(p / "scales.npz", allow_pickle=True); self.users = list(z["users"]); self.uix = {u: i for i, u in enumerate(self.users)}
        self.z = {k: z[k] for k in z.files}; self.gd, self.gt, self.levels = z["glob_dim"], z["glob_time"], z["levels"]; self.dims = torch.tensor(a["mod_dims"], device=self.dev)
    def _matrix(self, ev):
        X = np.zeros((len(ev), self.cfg["f_max"]), np.float32); names = {}
        for k, m in enumerate(self.mods):
            w = (ev["module"] == m).to_numpy()
            if not w.any(): continue
            sc = self.cfg["scaler"][m]; cols = sc["features"]; miss = [c for c in cols if c not in ev.columns]
            if miss: raise ValueError(f"{m} : colonnes manquantes {miss[:5]}")
            v = np.nan_to_num(ev.loc[w, cols].to_numpy(np.float32))
            X[w, :len(cols)] = np.clip((v - np.array(sc["mean"], np.float32)) / np.array(sc["std"], np.float32), -8, 8)
        return X.astype(np.float16)
    @torch.no_grad()
    def score(self, events, adaptive=None):
        # adaptive=True : marge récente de chaque utilisateur (60 jours avant la fin des données d'entraînement) et seuils des 3 derniers mois ;
        # adaptive=False : marge du fit et seuils d'octobre (premier passage)
        if adaptive is None: adaptive = bool(self.cfg.get("adaptive", {}).get("enabled", False))
        rec = adaptive and "scale_dim_recent" in self.z
        self.sd, self.st = (self.z["scale_dim_recent"], self.z["scale_time_recent"]) if rec else (self.z["scale_dim"], self.z["scale_time"])
        self.qgrid = {m: self.z[f"qgrid_{m}"] if adaptive or f"qgrid_fit_{m}" not in self.z else self.z[f"qgrid_fit_{m}"] for m in self.mods}
        ev = events.copy().reset_index(drop=True); ev["user"] = ev["user"].astype(str).str.strip().str.split("/").str[-1].str.upper()
        ev = ev[ev["module"].isin(self.mods)].reset_index(drop=True)
        ts = (pd.to_datetime(ev["timestamp"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
        users = np.array(sorted(ev["user"].unique())); ucode = np.searchsorted(users, ev["user"].to_numpy())
        mod = ev["module"].map({m: i for i, m in enumerate(self.mods)}).to_numpy(np.int8); ts = np.array(ts.to_numpy(np.int64), copy=True)
        um = np.isin(ev["module"].to_numpy(), self.cfg.get("untimed_modules", [])); ts[um] = ts[um] // 86400 * 86400
        tie = np.zeros(len(ev), np.int64)
        for k in range(len(self.mods)):
            w = np.flatnonzero(mod == k); tie[w] = tie_rank(ev["event_id"].to_numpy()[w])
        o = order_tokens(ucode, ts, mod, tie); ev, ucode, mod, ts = ev.iloc[o].reset_index(drop=True), ucode[o], mod[o], ts[o]
        timed = (~np.isin(ev["module"].to_numpy(), self.cfg.get("untimed_modules", []))).astype(np.float32)
        tf = build_stream(ucode, ts, timed); seq_start, seq_len, own_from = build_windows(ucode, self.cfg["max_len"], self.cfg["score_stride"])
        X = self._matrix(ev); su = users[ucode[seq_start]]
        uid = np.array([self.uc.get(u, (1, None))[0] for u in su], np.int64)
        prof = np.array([self.uc[u][1] if u in self.uc else [1] * len(self.cfg["profile_cols"]) for u in su], np.int64).reshape(len(su), -1)
        F = self.cfg["f_max"]; ed_all, et_all = np.zeros((len(ev), F), np.float32), np.zeros(len(ev), np.float32)
        for s in range(len(seq_start)):
            r = np.arange(seq_start[s], seq_start[s] + seq_len[s]); T = lambda a, dt: torch.as_tensor(a, dtype=dt, device=self.dev)[None]
            x, m_, t_ = T(X[r], torch.float16), T(mod[r], torch.int8), T(tf[r], torch.float32); real = torch.ones(1, len(r), dtype=torch.bool, device=self.dev)
            xr, tr, _ = self.model(x, m_, t_, real, T(uid[s:s + 1], torch.long)[0], T(prof[s:s + 1], torch.long)[0], torch.zeros((1, 0), device=self.dev))
            ef, et, se = token_errors(xr, tr, x, t_, m_, real, self.dims); o_ = int(own_from[s])
            ed_all[r[o_:]], et_all[r[o_:]] = se[0, o_:].cpu().numpy().astype(np.float16).astype(np.float32), et[0, o_:].cpu().numpy()
        ui = np.array([self.uix.get(u, -1) for u in users[ucode]]); dims = np.array(self.cfg["model_args"]["mod_dims"])
        sur = np.zeros(len(ev), np.float32); topi = np.zeros(len(ev), np.int64)
        for i in range(len(ev)):
            k, d = int(mod[i]), int(dims[mod[i]])
            sd = self.sd[ui[i], k, :d] if ui[i] >= 0 else self.gd[k, :d]; st = self.st[ui[i], k] if ui[i] >= 0 else self.gt[k]
            S = np.r_[np.log1p(ed_all[i, :d] / sd), np.log1p(et_all[i] / st) if timed[i] > 0 else -1.0]
            kk = min(self.cfg["top_dims"], d + 1); sur[i] = np.clip(-np.partition(-S, kk - 1)[:kk], 0, None).mean(); topi[i] = int(S.argmax())
        risk = np.zeros(len(ev)); thr = self.cfg["alert_thresholds"] if adaptive else self.cfg.get("alert_thresholds_fit", self.cfg["alert_thresholds"]); topn = []
        for k, m in enumerate(self.mods):
            w = mod == k
            if w.any(): risk[w] = np.interp(sur[w], self.qgrid[m], self.levels)
        for i in range(len(ev)):
            fn = self.cfg["scaler"][self.mods[int(mod[i])]]["features"]; topn.append("heure" if topi[i] >= len(fn) else fn[topi[i]])
        out = ev[["module", "event_id", "user", "timestamp"]].copy()
        out["surprise"], out["event_risk"] = sur.astype(np.float32), risk.astype(np.float32)
        out["alert"] = (sur >= np.array([thr[m] for m in self.mods])[mod]).astype(np.int8); out["top_feature"] = topn
        return out
