"""Fixed evaluation suites (data/continual/suites/<name>.npz + manifest.json), built ONCE from Data Agent data.

    python -m behavior_agent.continual.suites build --name stability --data-dir D --users A,B --from 2026-01-01 --to 2026-02-28
    python -m behavior_agent.continual.suites build --name attack --data-dir D --labels L.csv --users X,Y --from ... --to ...

A suite is a set of scoring windows (BehaviorScorer's windows, each token scored once with its earlier tokens as context)
with a role per token: normal / malicious / attack_context (from a label file of simulated Data Agent users; real users
have no labels -> normal). Use users that are NEVER trained on (separate users / seeds). A suite is never overwritten unless
--force: the gate compares versions on the same fixed data."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent.continual import tokens as T
from behavior_agent.continual.config import ContinualConfig
from behavior_agent.continual.evaluate_checkpoint import SUITES, SUITES_DIR
from behavior_agent.continual.registry import atomic_write_json
from behavior_agent.preprocess import fusion


def read_labels(path: str | Path | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame(columns=["event_id", "role", "scenario"])
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df.rename(columns={"id": "event_id", "label": "role"})
    if "scenario" not in df:
        df["scenario"] = ""
    return df[["event_id", "role", "scenario"] + [c for c in ("user", "ts_utc") if c in df]]


def token_roles(built: dict, table: T.TokenTable, labels: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """Role code and scenario index of every token (http tokens: their requests; volume tokens: the user's day)."""
    role = dict(zip(labels["event_id"].astype(str), labels["role"]))
    scen = dict(zip(labels["event_id"].astype(str), labels["scenario"]))
    src = {}
    h = built["modules"].get("http")
    if h is not None and len(h) and "source_ids" in h:
        src = {str(e): [str(i) for i in s] for e, s in zip(h["event_id"], h["source_ids"])}
    names = sorted({s for e, s in scen.items() if role.get(e) == "malicious" and s})
    tk = table.tokens
    codes = np.zeros(len(tk), np.int8); sc = np.full(len(tk), -1, np.int16)
    day_role: dict = {}
    for i, (m, e, u, d) in enumerate(zip(tk["module"], tk["event_id"], tk["user"], tk["day"])):
        if m == "volume":
            continue
        ids = src.get(e, [e]) if m == "http" else [e]
        rs = [role.get(x, "normal") for x in ids]
        r = "malicious" if "malicious" in rs else "attack_context" if "attack_context" in rs else "normal"
        codes[i] = T.ROLE_CODE[r]
        if r == "malicious":
            s = next((scen.get(x) for x in ids if role.get(x) == "malicious" and scen.get(x)), None)
            if s in names:
                sc[i] = names.index(s)
        k = (u, d)
        if r == "malicious" or (r == "attack_context" and day_role.get(k, ("normal", -1))[0] == "normal"):
            day_role[k] = (r, sc[i])
    for i, (m, u, d) in enumerate(zip(tk["module"], tk["user"], tk["day"])):
        if m == "volume" and (u, d) in day_role:
            r, s = day_role[(u, d)]; codes[i] = T.ROLE_CODE[r]; sc[i] = s
    return codes, sc, names


def build(name: str, data_dir: str, users: list[str], start: str, end: str, cfg: ContinualConfig, labels: str | None = None,
          folder: str | Path = SUITES_DIR, force: bool = False) -> dict:
    if name not in SUITES:
        raise ValueError(f"suite name must be one of {SUITES}")
    folder = Path(folder); out = folder / f"{name}.npz"
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists: suites are fixed (use --force to rebuild)")
    built = fusion.build_all(Path(data_dir), path_adapter=cfg.path_adapter)
    tab = T.token_table(built["events"])
    lab = read_labels(labels)
    codes, sc, names = token_roles(built, tab, lab)
    us = {u.upper() for u in users}
    tk = tab.tokens
    rows = np.flatnonzero(tk["user"].isin(us) & (tk["day"] <= end))
    own = np.flatnonzero(tk["user"].isin(us) & (tk["day"] >= start) & (tk["day"] <= end))
    ws = T.windows(tab, rows, stride=T.model_config()["score_stride"], source=name, roles=codes, scen=sc, scen_names=names, own_rows=own)
    digest = ws.save(out)
    o = ws.own & ws.real
    man_p = folder / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}
    man[name] = {"digest": digest, "users": sorted(us), "days": [start, end], "windows": len(ws), "scored_tokens": int(o.sum()),
                 "malicious_tokens": int((ws.label[o] == 1).sum()), "attack_context_tokens": int((ws.label[o] == 2).sum()),
                 "scenarios": names, "labels_file": labels, "data_dir": str(data_dir),
                 "created": datetime.now().isoformat(timespec="seconds")}
    atomic_write_json(man_p, man)
    return man[name]


def main():
    from behavior_agent.continual import config as cf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--name", required=True, choices=SUITES); b.add_argument("--data-dir", required=True)
    b.add_argument("--users", required=True); b.add_argument("--from", dest="start", required=True); b.add_argument("--to", dest="end", required=True)
    b.add_argument("--labels"); b.add_argument("--force", action="store_true"); b.add_argument("--config")
    a = ap.parse_args()
    print(json.dumps(build(a.name, a.data_dir, a.users.split(","), a.start, a.end, cf.load(a.config), a.labels, force=a.force), indent=2))


if __name__ == "__main__":
    main()
