"""behavior_agent/continual: evaluation gate on hand-made fixtures, registry and deployment."""
from __future__ import annotations

import json

import numpy as np
import pytest

from behavior_agent.continual import evaluate_checkpoint as E, registry as R
from behavior_agent.continual.config import ContinualConfig


def m(ref, cand, ci=None):
    rel = (cand - ref) / max(abs(ref), 1e-3)
    return {"reference": ref, "candidate": cand, "delta": cand - ref, "rel_delta": rel,
            "delta_ci": ci if ci is not None else [cand - ref - 0.001, cand - ref + 0.001], "rel_delta_ci": None}


def good():
    return {"stability": {"recon_loss": m(0.100, 0.100), "fpr": m(0.002, 0.002)},
            "plasticity": {"recon_loss": m(0.200, 0.180, [-0.03, -0.01]), "fpr": m(0.003, 0.002)},
            "attack": {"recall": m(0.40, 0.40), "recall|S1_leak": m(0.5, 0.5), "recall|S3_keylogger": m(0.2, 0.2), "fpr": m(0.002, 0.002)}}


def test_all_good_promotes():
    g = E.gate(good(), ContinualConfig())
    assert g["decision"] == "PROMOTE" and all(v["pass"] for v in g["suites"].values())


def test_stability_drop_over_2_percent_rolls_back():
    f = good(); f["stability"]["recon_loss"] = m(0.100, 0.1025)                    # +2.5 %
    g = E.gate(f, ContinualConfig())
    assert g["decision"] == "ROLLBACK" and not g["suites"]["stability"]["pass"]
    f = good(); f["stability"]["recon_loss"] = m(0.100, 0.1015)                    # +1.5 %: allowed
    assert E.gate(f, ContinualConfig())["decision"] == "PROMOTE"


def test_no_plasticity_gain_rolls_back():
    f = good(); f["plasticity"]["recon_loss"] = m(0.200, 0.199, [-0.004, 0.002])   # 0.5 %, CI includes 0
    g = E.gate(f, ContinualConfig())
    assert g["decision"] == "ROLLBACK" and not g["suites"]["plasticity"]["pass"]
    f = good(); f["plasticity"]["recon_loss"] = m(0.200, 0.190, [-0.02, 0.001])    # 5 % but CI includes 0
    assert E.gate(f, ContinualConfig())["decision"] == "ROLLBACK"


def test_attack_recall_drop_rolls_back():
    f = good(); f["attack"]["recall|S3_keylogger"] = m(0.2, 0.15)                  # one scenario drops 25 %
    g = E.gate(f, ContinualConfig())
    assert g["decision"] == "ROLLBACK" and not g["suites"]["attack"]["pass"]
    f = good(); f["attack"]["recall"] = m(0.40, 0.38)                              # overall drops 5 %
    assert E.gate(f, ContinualConfig())["decision"] == "ROLLBACK"


def test_attack_suite_can_be_disabled():
    f = good(); f["attack"]["recall"] = m(0.40, 0.0); del f["attack"]
    g = E.gate(f, ContinualConfig(attack_suite_enabled=False))
    assert g["decision"] == "PROMOTE" and g["suites"]["attack"].get("skipped")


def test_bootstrap_metrics_and_cis_on_outputs():
    rng = np.random.default_rng(0); W, n = 40, 4000
    win = rng.integers(0, W, n); lab = (rng.random(n) < 0.05).astype(int)
    base = {"window": win, "mod": np.zeros(n, int), "loss": rng.random(n), "alert": (rng.random(n) < 0.3).astype(int),
            "surprise": rng.random(n), "risk": rng.random(n), "label": lab, "scen": np.where(lab == 1, 0, -1),
            "scen_names": ["S1_leak"], "n_windows": W}
    cand = {**base, "loss": base["loss"] * 0.9}
    c = E.compare(base, cand, ContinualConfig(bootstrap=300), rng)
    assert c["recon_loss"]["rel_delta"] == pytest.approx(-0.1, abs=1e-9)
    lo, hi = c["recon_loss"]["delta_ci"]; assert lo < c["recon_loss"]["delta"] < hi < 0
    assert c["recall"]["delta"] == 0 and "recall|S1_leak" in c and "roc_auc|authentication" in c


def test_semver_bumps():
    assert R.bump("1.0.0", "minor") == "1.1.0" and R.bump("1.1.0", "patch") == "1.1.1" and R.bump("1.4.2", "major") == "2.0.0"


def test_registry_atomic_writes_swap_and_rollback(tmp_path):
    p = tmp_path / "registry.json"
    reg = R.Registry(p)
    reg.add("1.0.0", {"kind": "base"}, status="active")
    assert reg.next_version("minor") == "1.1.0"
    reg.add("1.1.0", {"kind": "adapter"}); reg.set_status("1.1.0", "rolled_back", "gate ROLLBACK")
    assert reg.next_version("minor") == "1.2.0"                     # a rejected number is never reused
    reg.add("1.2.0", {"kind": "adapter"}); reg.set_status("1.2.0", "active", "promoted")
    d = json.loads(p.read_text())
    assert d["active"] == "1.2.0" and d["versions"]["1.0.0"]["status"] == "retired" and d["versions"]["1.2.0"]["previous_active"] == "1.0.0"
    assert not list(tmp_path.glob("*.tmp"))                         # temp files renamed away
    assert R.Registry(p).rollback() == "1.0.0"
    d = json.loads(p.read_text())
    assert d["active"] == "1.0.0" and d["versions"]["1.2.0"]["status"] == "rolled_back"
    with pytest.raises(RuntimeError):
        R.Registry(p).rollback()                                    # 1.0.0 has no previous version


def test_atomic_write_keeps_the_old_file_on_failure(tmp_path, monkeypatch):
    p = tmp_path / "r.json"; R.atomic_write_json(p, {"a": 1})

    def broken_dump(obj, f, **kw):
        f.write('{"a": 2, "trunc'); raise OSError("disk full")     # crash in the middle of writing
    monkeypatch.setattr(R.json, "dump", broken_dump)
    with pytest.raises(OSError):
        R.atomic_write_json(p, {"a": 2})
    monkeypatch.undo()
    assert json.loads(p.read_text()) == {"a": 1} and not list(tmp_path.glob("*.tmp"))


def test_local_backend_swaps_and_rolls_back(tmp_path, monkeypatch):
    from behavior_agent.continual import deploy

    class FakeScorer:
        def __init__(self, v): self.version = v
        def health_check(self): return {"ok": True, "version": self.version}
        def score(self, ev): return self.version
    monkeypatch.setattr(R, "version_scorer", lambda reg, v, cfg: FakeScorer(v))
    reg = R.Registry(tmp_path / "registry.json")
    reg.add("1.0.0", {"kind": "base"}, status="active"); reg.add("1.1.0", {"kind": "adapter"})
    be = deploy.LocalScorerBackend(ContinualConfig(), reg)
    assert be.score(None) == "1.0.0"
    be.swap_active("1.1.0"); assert be.score(None) == "1.1.0" and reg.active() == "1.1.0"
    assert be.rollback() == "1.0.0" and be.score(None) == "1.0.0" and reg.get("1.1.0")["status"] == "rolled_back"
    with pytest.raises(NotImplementedError):
        deploy.VLLMBackendStub().swap_active("1.1.0")
