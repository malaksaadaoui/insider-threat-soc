"""Experience replay: every training dataset = exactly new_ratio NEW windows + (1 - new_ratio) ANCHOR windows.

Anchor sources (Data Agent data only, stored under data/continual/anchors/):
  baseline   each user's verified clean initial period (baseline.npz). A period is used only when it is listed in
             data/continual/anchors/baseline_verified.json ({"USER": {"start": ..., "end": ..., "verified_by": ...}}):
             someone checked it. Frozen once stored: a user's baseline is never rebuilt.
  core       a fixed set of company core workflows (core.npz), registered once with `register-core`.
  reservoir  windows kept from earlier PROMOTED cycles, fixed capacity, reservoir sampling (seeded, state saved).
Cycle 1 (empty reservoir): anchors = the verified baselines (the core set too, if registered and enabled).

Sampling: whole windows (up to max_len consecutive tokens of one user's stream, the unit the model reads), never isolated
events. Strata = (source, user, dominant module of the window); round-robin over the strata, random order inside each
stratum (seeded), so no user, module or source dominates. Exactness: with new_ratio = p/q (as a fraction), the dataset has
k*p new and k*(q-p) anchor windows, k as large as the available windows allow (new windows are subsampled when anchors are
scarce). A manifest records sources, counts, ratios, seed and hashes."""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from behavior_agent.continual.config import CONTINUAL_DIR, ContinualConfig
from behavior_agent.continual.tokens import WindowSet

ANCHOR_DIR = CONTINUAL_DIR / "anchors"


def stratified_pick(ws: WindowSet, n: int, rng: np.random.Generator) -> np.ndarray:
    """n window indices: round-robin over the sources, inside a source round-robin over (user, dominant module) strata,
    random order inside each stratum (seeded)."""
    if n >= len(ws):
        return np.arange(len(ws))
    dom = ws.dominant_module()
    by_src: dict = {}
    for i, (src, u, m) in enumerate(zip(ws.source, ws.user, dom)):
        by_src.setdefault(str(src), {}).setdefault((str(u), int(m)), []).append(i)
    srcs = [s for s in rng.permutation(sorted(by_src))]
    queues = {s: [list(rng.permutation(by_src[s][k])) for k in [sorted(by_src[s])[j] for j in rng.permutation(len(by_src[s]))]]
              for s in srcs}
    pos = {s: 0 for s in srcs}
    out = []
    while len(out) < n:
        progressed = False
        for s in srcs:
            qs = queues[s]
            for _ in range(len(qs)):                     # next non-empty stratum of this source
                q = qs[pos[s] % len(qs)]; pos[s] += 1
                if q:
                    out.append(q.pop()); progressed = True
                    break
            if len(out) == n:
                break
        if not progressed:
            break
    return np.sort(np.array(out, np.int64))


def split_counts(n_new: int, n_anchor: int, new_ratio: float) -> tuple[int, int]:
    f = Fraction(new_ratio).limit_denominator(100)
    p, q = f.numerator, f.denominator
    if not 0 < p < q:
        raise ValueError("new_ratio must be strictly between 0 and 1")
    k = min(n_new // p, n_anchor // (q - p))
    return k * p, k * (q - p)


class AnchorStore:
    def __init__(self, folder: str | Path = ANCHOR_DIR):
        self.dir = Path(folder); self.dir.mkdir(parents=True, exist_ok=True)

    def _load(self, name: str) -> WindowSet:
        p = self.dir / f"{name}.npz"
        return WindowSet.load(p) if p.exists() else WindowSet.empty()

    def baseline(self) -> WindowSet:
        return self._load("baseline")

    def core(self) -> WindowSet:
        return self._load("core")

    def reservoir(self) -> WindowSet:
        return self._load("reservoir")

    def verified_baselines(self) -> dict:
        p = self.dir / "baseline_verified.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def add_baselines(self, ws_by_user: dict) -> list[str]:
        """Store the baseline windows of users who have none yet (a stored baseline is frozen)."""
        cur = self.baseline()
        have = set(cur.user)
        new = [ws.with_source("baseline") for u, ws in sorted(ws_by_user.items()) if u not in have and len(ws)]
        if new:
            WindowSet.concat([cur] + new).save(self.dir / "baseline.npz")
        return [str(w.user[0]) for w in new]

    def register_core(self, ws: WindowSet, force: bool = False) -> str:
        p = self.dir / "core.npz"
        if p.exists() and not force:
            raise FileExistsError("core workflows are already registered (fixed set); use force=True to replace them")
        return ws.with_source("core").save(p)

    def update_reservoir(self, ws: WindowSet, capacity: int, seed: int) -> dict:
        """Algorithm R over all windows ever offered (state: number seen + rng state), fixed capacity."""
        st_p = self.dir / "reservoir_state.json"
        st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {"seen": 0, "seed": seed, "rng": None}
        rng = np.random.default_rng(st["seed"])
        if st["rng"]:
            rng.bit_generator.state = st["rng"]
        res = self.reservoir()
        have = set(res.wid)
        ws = ws.subset([i for i, w in enumerate(ws.wid) if w not in have]).with_source("reservoir")
        keep = list(range(len(res))); pool = WindowSet.concat([res, ws]); seen = st["seen"]
        for j in range(len(ws)):
            seen += 1
            if len(keep) < capacity:
                keep.append(len(res) + j)
            else:
                r = int(rng.integers(0, seen))
                if r < capacity:
                    keep[r] = len(res) + j
        pool.subset(sorted(keep)).save(self.dir / "reservoir.npz") if keep else None
        st.update(seen=seen, rng=rng.bit_generator.state)
        st_p.write_text(json.dumps(st, default=int), encoding="utf-8")
        return {"offered": len(ws), "seen_total": seen, "kept": len(keep), "capacity": capacity}


def anchors_for_cycle(store: AnchorStore, cfg: ContinualConfig, cycle_number: int) -> WindowSet:
    parts = [store.baseline()]
    if cfg.use_core_workflows:
        parts.append(store.core())
    if cycle_number > 1:
        parts.append(store.reservoir())
    return WindowSet.concat(parts)


def build_dataset(new: WindowSet, anchors: WindowSet, cfg: ContinualConfig) -> tuple[WindowSet, dict]:
    """Exact new_ratio mix, stratified, deterministic for a seed. Returns (dataset, manifest)."""
    if not len(anchors):
        raise ValueError("no anchor windows: register the verified baselines (anchors/baseline_verified.json) before cycle 1")
    rng = np.random.default_rng(cfg.seed)
    n_new, n_anc = split_counts(len(new), len(anchors), cfg.new_ratio)
    if n_new == 0:
        raise ValueError(f"not enough windows for a {cfg.new_ratio:.0%} / {1 - cfg.new_ratio:.0%} mix "
                         f"({len(new)} new, {len(anchors)} anchors)")
    ni = stratified_pick(new, n_new, rng); ai = stratified_pick(anchors, n_anc, rng)
    a, b = new.subset(ni).with_source("new"), anchors.subset(ai)
    ds = WindowSet.concat([a, b])
    count = lambda arr: {str(k): int(v) for k, v in zip(*np.unique(arr.astype(str), return_counts=True))}
    manifest = {"seed": cfg.seed, "new_ratio": cfg.new_ratio, "windows": len(ds), "new_windows": len(a), "anchor_windows": len(b),
                "actual_new_ratio": len(a) / len(ds), "available": {"new": len(new), "anchors": len(anchors)},
                "anchor_sources": count(b.source), "by_user": {"new": count(a.user), "anchors": count(b.user)},
                "by_module": {"new": count(np.array(a.dominant_module())), "anchors": count(np.array(b.dominant_module()))},
                "tokens": {"new": int(a.real.sum()), "anchors": int(b.real.sum())},
                "hashes": {"new": a.digest(), "anchors": b.digest(), "dataset": ds.digest()},
                "window_ids": {"new": list(map(str, a.wid)), "anchors": list(map(str, b.wid))}}
    return ds, manifest


def main():
    ap = argparse.ArgumentParser(description="anchor store maintenance")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("register-core", help="register the fixed core-workflows anchor set from a Data Agent export")
    c.add_argument("--data-dir", required=True); c.add_argument("--users", required=True)
    c.add_argument("--from", dest="start", required=True); c.add_argument("--to", dest="end", required=True)
    c.add_argument("--force", action="store_true")
    sub.add_parser("status")
    a = ap.parse_args()
    store = AnchorStore()
    if a.cmd == "register-core":
        from behavior_agent.continual import config as cf, tokens as T
        cfg = cf.load(); tab = T.token_table(T.load_events(a.data_dir, cfg.path_adapter))
        users = {u.strip().upper() for u in a.users.split(",")}
        rows = np.flatnonzero(tab.tokens["user"].isin(users) & (tab.tokens["day"] >= a.start) & (tab.tokens["day"] <= a.end))
        print(json.dumps({"core_hash": store.register_core(T.windows(tab, rows), a.force), "tokens": len(rows)}))
    else:
        print(json.dumps({k: len(getattr(store, k)()) for k in ("baseline", "core", "reservoir")}))


if __name__ == "__main__":
    main()
