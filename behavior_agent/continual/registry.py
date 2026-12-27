"""Version registry: data/continual/registry.json (atomic writes: temp file + rename) with an "active" pointer.

Semantic versions
  MAJOR  new base model or new input contract: incompatible, full recalibration (v2.0.0)
  MINOR  a new monthly adapter promoted by the gate (v1.0.0 -> v1.1.0)
  PATCH  new thresholds / metadata only, same weights (v1.1.0 -> v1.1.1)
Status: candidate | shadow | active | rolled_back | retired. Exactly one version is active.
v1.0.0 = the frozen base model (no adapter) calibrated on the verified clean baseline of the Data Agent users:

    python -m behavior_agent.continual.registry init --data-dir data/pipeline/unified
    python -m behavior_agent.continual.registry status
    python -m behavior_agent.continual.registry rollback          # one command: back to the previous active version"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

from behavior_agent.continual.config import CONTINUAL_DIR, ContinualConfig

REGISTRY_PATH = CONTINUAL_DIR / "registry.json"
VERSIONS_DIR = CONTINUAL_DIR / "versions"
STATUSES = {"candidate", "shadow", "active", "rolled_back", "retired"}


def atomic_write_json(path: str | Path, obj) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def bump(version: str, kind: str) -> str:
    ma, mi, pa = (int(x) for x in version.split("."))
    if kind == "major":
        return f"{ma + 1}.0.0"
    if kind == "minor":
        return f"{ma}.{mi + 1}.0"
    if kind == "patch":
        return f"{ma}.{mi}.{pa + 1}"
    raise ValueError(f"unknown bump {kind!r}")


def _key(v: str):
    return tuple(int(x) for x in v.split("."))


class Registry:
    def __init__(self, path: str | Path = REGISTRY_PATH):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"active": None, "versions": {}, "history": []}

    def save(self) -> None:
        atomic_write_json(self.path, self.data)

    def active(self) -> str | None:
        return self.data["active"]

    def get(self, v: str) -> dict:
        if v not in self.data["versions"]:
            raise KeyError(f"unknown version {v}")
        return self.data["versions"][v]

    def versions(self) -> list[str]:
        return sorted(self.data["versions"], key=_key)

    def latest(self) -> str | None:
        vs = self.versions()
        return vs[-1] if vs else None

    def next_version(self, kind: str) -> str:
        """The next free version of this kind after the latest one (MINOR candidates never reuse a rolled-back number)."""
        base = self.latest() or "1.0.0"
        if kind == "minor":
            ma = _key(base)[0]
            mi = max([_key(v)[1] for v in self.versions() if _key(v)[0] == ma] + [0])
            return f"{ma}.{mi + 1}.0"
        return bump(self.active() or base, kind)

    def add(self, version: str, meta: dict, status: str = "candidate") -> dict:
        if version in self.data["versions"]:
            raise ValueError(f"version {version} already exists")
        if status not in STATUSES:
            raise ValueError(status)
        rec = {"version": version, "status": status, "created": datetime.now().isoformat(timespec="seconds"), **meta}
        self.data["versions"][version] = rec
        if status == "active":
            self._activate(version, "registered as active")
        self.save()
        return rec

    def set_status(self, version: str, status: str, note: str = "") -> None:
        if status not in STATUSES:
            raise ValueError(status)
        if status == "active":
            self._activate(version, note)
        else:
            self.get(version)["status"] = status
            if self.data["active"] == version:
                self.data["active"] = None
        self.data["history"].append({"time": datetime.now().isoformat(timespec="seconds"), "version": version, "status": status, "note": note})
        self.save()

    def update(self, version: str, **fields) -> None:
        self.get(version).update(fields); self.save()

    def _activate(self, version: str, note: str) -> None:
        prev = self.data["active"]
        if prev and prev != version:
            self.data["versions"][prev]["status"] = "retired"
            self.get(version)["previous_active"] = prev
        self.get(version)["status"] = "active"
        self.get(version)["activated"] = datetime.now().isoformat(timespec="seconds")
        self.data["active"] = version
        self.data["history"].append({"time": datetime.now().isoformat(timespec="seconds"), "version": version, "status": "active",
                                     "previous_active": prev, "note": note})

    def rollback(self, note: str = "manual rollback") -> str:
        """Active version -> rolled_back; its previous active version becomes active again. Returns the new active version."""
        cur = self.active()
        if cur is None:
            raise RuntimeError("no active version")
        prev = self.get(cur).get("previous_active")
        if not prev:
            raise RuntimeError(f"{cur} has no previous active version to roll back to")
        self.get(cur)["status"] = "rolled_back"
        self.get(prev)["status"] = "active"
        self.data["active"] = prev
        self.data["history"].append({"time": datetime.now().isoformat(timespec="seconds"), "version": prev, "status": "active",
                                     "rolled_back": cur, "note": note})
        self.save()
        return prev


def version_dir(version: str) -> Path:
    return VERSIONS_DIR / version


def version_scorer(reg: Registry, version: str, cfg: ContinualConfig):
    from behavior_agent.continual import calibration as C, scorer as S
    rec = reg.get(version)
    return S.VersionScorer(S.load_model(rec.get("adapter_dir")), C.Calibration.load(rec["calibration_dir"]), version, cfg.top_dims)


def init(data_dir: str, cfg: ContinualConfig, reg: Registry | None = None, log=print) -> dict:
    """v1.0.0 = base model, calibrated on the verified clean baselines (anchors/baseline_verified.json)."""
    import numpy as np
    from behavior_agent.continual import calibration as C, lora, replay, scorer as S, tokens as T
    reg = reg or Registry()
    if reg.data["versions"]:
        raise RuntimeError("the registry already has versions")
    store = replay.AnchorStore(); ver = store.verified_baselines()
    if not ver:
        raise RuntimeError("no verified baseline: write data/continual/anchors/baseline_verified.json first")
    tab = T.token_table(T.load_events(data_dir, cfg.path_adapter))
    tk = tab.tokens
    mask = np.zeros(len(tab), bool)
    for u, p in ver.items():
        mask |= ((tk["user"] == u.upper()) & (tk["day"] >= p["start"]) & (tk["day"] <= p["end"])).to_numpy()
    rows = np.flatnonzero(mask)
    model = S.load_model(None)
    e = T.table_errors(model, tab, rows)
    cal = C.fit(e["e_dim"], e["e_time"], e["mod"], e["timed"], cfg.alert_quantile, cfg.top_dims,
                {"version": "1.0.0", "calibrated_on": "verified clean baselines", "users": sorted(ver)})
    vd = version_dir("1.0.0"); paths = cal.save(vd)
    # the baselines become the first anchors
    by_user = {u.upper(): T.windows(tab, rows[(tk["user"].to_numpy()[rows] == u.upper())]) for u in ver}
    added = store.add_baselines(by_user)
    m = T.load_base_model(); lora_counts = lora.param_counts(m)
    rec = reg.add("1.0.0", {"kind": "base", "adapter_dir": None, "calibration_dir": str(vd), "parent": None,
                            "data_window": {p_u: [p["start"], p["end"]] for p_u, p in ver.items()},
                            "hashes": {"model_pt": T.sha256_file(T.model_file()), "calibration": T.sha256_file(paths["npz"])},
                            "params": lora_counts, "calibration_tokens": cal.n_tokens}, status="active")
    log(f"registered 1.0.0 (base model), calibrated on {len(rows)} tokens; baseline anchors stored for {added}")
    return rec


def main():
    from behavior_agent.continual import config as cf
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init"); i.add_argument("--data-dir", required=True); i.add_argument("--config")
    sub.add_parser("status")
    r = sub.add_parser("rollback"); r.add_argument("--note", default="manual rollback")
    a = ap.parse_args()
    reg = Registry()
    if a.cmd == "init":
        init(a.data_dir, cf.load(a.config), reg)
    elif a.cmd == "rollback":
        print(json.dumps({"active": reg.rollback(a.note)}))
        return
    print(json.dumps({"active": reg.active(), "versions": {v: reg.get(v)["status"] for v in reg.versions()}}, indent=2))


if __name__ == "__main__":
    main()
