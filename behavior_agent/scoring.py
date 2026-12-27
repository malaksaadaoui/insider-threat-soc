"""Incremental scoring with the unchanged Fusion Model (model.pt through the package's own BehaviorScorer).

* Only CLOSED days are scored (an HTTP token and the volume token summarise a whole day, as in training).
* Every token is scored once: results are stored in SQLite with PRIMARY KEY (module, event_id); later runs skip them.
* Each user's new tokens are given to the model preceded by up to max_len - 1 = 127 earlier tokens of the same user
  (the model reads one continuous stream per user); only the new tokens' scores are kept.
* Next to the score (made with the package's own scales, i.e. the module-wide scale for every employee of this company),
  the raw reconstruction errors of every token are stored (table errors): personal cards (behavior_agent/cards.py) re-score
  them with each employee's own scale without running the model again.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent import artifacts
from behavior_agent.preprocess import fusion

SCHEMA = """
CREATE TABLE IF NOT EXISTS scores(
  module TEXT NOT NULL, event_id TEXT NOT NULL, user TEXT NOT NULL, timestamp TEXT NOT NULL, day TEXT NOT NULL,
  surprise REAL, event_risk REAL, alert INTEGER, top_feature TEXT,
  context_tokens INTEGER, scored_at TEXT NOT NULL, run_id TEXT NOT NULL,
  PRIMARY KEY(module, event_id));
CREATE INDEX IF NOT EXISTS ix_scores_user ON scores(user, timestamp);
CREATE TABLE IF NOT EXISTS errors(
  module TEXT NOT NULL, event_id TEXT NOT NULL, mod INTEGER NOT NULL, timed REAL NOT NULL, e_dim BLOB NOT NULL, e_time REAL NOT NULL,
  PRIMARY KEY(module, event_id));
CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, started_at TEXT, through_day TEXT, n_candidates INTEGER, n_scored INTEGER, n_skipped_open_day INTEGER, n_already_scored INTEGER);
"""


class ScoreStore:
    def __init__(self, path: str | Path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.executescript(SCHEMA)
        n_s = self.db.execute("SELECT COUNT(*) FROM scores").fetchone()[0]
        n_e = self.db.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
        if n_s and n_e < n_s:          # store written before errors were kept: score everything again, once
            self.db.execute("DELETE FROM scores"); self.db.execute("DELETE FROM errors"); self.db.commit()
            self.rescored_for_errors = True
        else:
            self.rescored_for_errors = False

    def scored_keys(self) -> set[tuple[str, str]]:
        return set(self.db.execute("SELECT module, event_id FROM scores").fetchall())

    def insert_errors(self, tokens: pd.DataFrame, mod: np.ndarray, timed: np.ndarray, e_dim: np.ndarray, e_time: np.ndarray):
        dims = artifacts.load().model_config["model_args"]["mod_dims"]
        rows = [(m, e, int(k), float(t), e_dim[i, :dims[int(k)]].astype(np.float32).tobytes(), float(e_time[i]))
                for i, (m, e, k, t) in enumerate(zip(tokens["module"], tokens["event_id"], mod, timed))]
        self.db.executemany("INSERT INTO errors VALUES(?,?,?,?,?,?) ON CONFLICT(module, event_id) DO NOTHING", rows)
        self.db.commit()

    def all_errors(self) -> dict:
        """Raw errors of every stored token, aligned with all_scores() order (user, timestamp)."""
        q = """SELECT s.module, s.event_id, e.mod, e.timed, e.e_dim, e.e_time FROM scores s JOIN errors e
               ON s.module = e.module AND s.event_id = e.event_id ORDER BY s.user, s.timestamp"""
        rows = self.db.execute(q).fetchall()
        F = artifacts.load().model_config["f_max"]
        e_dim = np.zeros((len(rows), F), np.float32)
        for i, r in enumerate(rows):
            v = np.frombuffer(r[4], np.float32); e_dim[i, :len(v)] = v
        return {"module": [r[0] for r in rows], "event_id": [r[1] for r in rows], "mod": np.array([r[2] for r in rows], np.int64),
                "timed": np.array([r[3] for r in rows], np.float32), "e_dim": e_dim, "e_time": np.array([r[5] for r in rows], np.float32)}

    def insert(self, df: pd.DataFrame, run_id: str) -> int:
        now = datetime.now().isoformat(timespec="seconds")
        rows = [(r.module, r.event_id, r.user, pd.Timestamp(r.timestamp).isoformat(), pd.Timestamp(r.timestamp).strftime("%Y-%m-%d"),
                 float(r.surprise), float(r.event_risk), int(r.alert), str(r.top_feature), int(r.context_tokens), now, run_id) for r in df.itertuples()]
        before = self.db.total_changes
        self.db.executemany("INSERT INTO scores VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(module, event_id) DO NOTHING", rows)
        self.db.commit()
        return self.db.total_changes - before

    def all_scores(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM scores ORDER BY user, timestamp", self.db, parse_dates=["timestamp"])

    def close(self):
        self.db.close()


def scorer():
    from behavior_agent import model_errors
    return model_errors.scorer()


def stream_order(events: pd.DataFrame) -> pd.DataFrame:
    """The scorer's own token order (order_tokens: user, day, time, module code, event-id rank within the module)."""
    inf = fusion.inference_module(); mods = artifacts.load().model_config["modules"]
    ev = events.reset_index(drop=True).copy()
    ts = ((pd.to_datetime(ev["timestamp"]) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).to_numpy(np.int64)
    users = np.array(sorted(ev["user"].unique())); ucode = np.searchsorted(users, ev["user"].to_numpy())
    mod = ev["module"].map({m: i for i, m in enumerate(mods)}).to_numpy(np.int8)
    tie = np.zeros(len(ev), np.int64)
    for k in range(len(mods)):
        w = np.flatnonzero(mod == k)
        if len(w):
            tie[w] = inf.tie_rank(ev["event_id"].to_numpy()[w])
    o = inf.order_tokens(ucode, ts, mod, tie)
    return ev.iloc[o].reset_index(drop=True)


def score_new(events: pd.DataFrame, store: ScoreStore, through_day: str | None = None, run_id: str | None = None) -> dict:
    """Score every not-yet-scored token whose calendar day is <= through_day (default: yesterday = last closed day)."""
    run_id = run_id or datetime.now().strftime("run_%Y%m%dT%H%M%S")
    cfg = artifacts.load().model_config
    ctx_len = cfg["max_len"] - 1
    if through_day is None:
        through_day = (pd.Timestamp.now().normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    cutoff = pd.Timestamp(through_day) + pd.Timedelta(days=1)
    if events.empty:
        return {"run_id": run_id, "through_day": through_day, "n_candidates": 0, "n_scored": 0}
    ev = stream_order(events)
    done = store.scored_keys()
    key_done = np.array([(m, e) in done for m, e in zip(ev["module"], ev["event_id"])], bool)
    closed = (pd.to_datetime(ev["timestamp"]) < cutoff).to_numpy()
    todo = closed & ~key_done
    outs, n_ctx_total = [], 0
    for u, idx in ev.groupby("user", sort=False).indices.items():
        idx = np.sort(idx)
        new = idx[todo[idx]]
        if not len(new):
            continue
        first = int(np.searchsorted(idx, new[0]))
        last = int(np.searchsorted(idx, new[-1]))
        ctx = idx[max(0, first - ctx_len):first]
        batch = ev.iloc[idx[max(0, first - ctx_len):last + 1]]          # earlier tokens as context, nothing skipped in between
        sc = scorer(); e = sc.errors(batch)
        sd, st = sc.default_scales(e["tokens"]["user"].to_numpy(), e["mod"])
        res = pd.concat([e["tokens"].reset_index(drop=True), sc.surprise(e["mod"], e["timed"], e["e_dim"], e["e_time"], sd, st)], axis=1)
        keep = res.set_index(["module", "event_id"]).index.isin(list(zip(ev.iloc[new]["module"], ev.iloc[new]["event_id"])))
        res = res[keep].copy(); res["context_tokens"] = len(ctx); n_ctx_total += len(ctx)
        store.insert_errors(e["tokens"][keep], e["mod"][keep], e["timed"][keep], e["e_dim"][keep], e["e_time"][keep])
        outs.append(res)
    n_scored = store.insert(pd.concat(outs, ignore_index=True), run_id) if outs else 0
    info = {"run_id": run_id, "through_day": through_day, "n_candidates": int(len(ev)), "n_scored": int(n_scored),
            "n_skipped_open_day": int((~closed & ~key_done).sum()), "n_already_scored": int(key_done.sum())}
    store.db.execute("INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?,?,?)", (run_id, datetime.now().isoformat(timespec="seconds"), through_day,
                     info["n_candidates"], info["n_scored"], info["n_skipped_open_day"], info["n_already_scored"]))
    store.db.commit()
    return info
