"""behavior_agent/continual: LoRA wrapper, errors parity, training safety (tokens.py, lora.py, train_cycle.py)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from behavior_agent import artifacts
from behavior_agent.continual import lora, scorer as S, train_cycle
from behavior_agent.continual import tokens as T
from behavior_agent.continual.config import ContinualConfig

DATA = artifacts.ROOT / "data" / "pipeline" / "unified"


def random_windows(n=12, L=40, seed=0, user="U1") -> T.WindowSet:
    cfg = T.model_config(); F = cfg["f_max"]; dims = cfg["model_args"]["mod_dims"]
    rng = np.random.default_rng(seed)
    mod = rng.integers(0, len(dims), (n, L)).astype(np.int8)
    x = np.zeros((n, L, F), np.float16)
    for i in range(n):
        for j in range(L):
            x[i, j, :dims[mod[i, j]]] = rng.normal(0, 1, dims[mod[i, j]])
    tf = rng.uniform(-1, 1, (n, L, 8)).astype(np.float32); tf[..., 4] = 1.0
    real = np.ones((n, L), bool)
    full = lambda a: np.pad(a, [(0, 0), (0, cfg["max_len"] - L)] + [(0, 0)] * (a.ndim - 2))
    o = np.array([user] * n, dtype=object)
    return T.WindowSet(full(x), full(mod), full(tf), full(real), full(real), o, np.array(["2026-01-01"] * n, dtype=object),
                       np.array([f"{user}|{i}" for i in range(n)], dtype=object), np.array(["new"] * n, dtype=object))


def test_untrained_lora_gives_identical_scores():
    ws = random_windows()
    base = T.load_base_model(); adapted = T.load_base_model()
    lora.attach(adapted, r=16, alpha=32)
    se0, et0 = T.window_errors(base, ws); se1, et1 = T.window_errors(adapted, ws)
    assert np.array_equal(se0, se1) and np.array_equal(et0, et1)


@pytest.mark.parametrize("r,expected", [(4, 24576), (8, 49152), (16, 98304)])
def test_parameter_counts(r, expected):
    m = T.load_base_model(); lora.attach(m, r=r, alpha=2 * r)
    c = lora.param_counts(m)
    assert c["lora_parameters"] == c["trainable_parameters"] == expected
    assert c["base_parameters"] == sum(v.numel() for v in torch.load(T.model_file()).values())


def test_bottleneck_target_is_optional():
    m = T.load_base_model(); a = lora.attach(m, r=4, alpha=8, bottleneck=True)
    assert "bott.0.weight" in a and "bott.3.weight" in a
    m2 = T.load_base_model(); assert "bott.0.weight" not in lora.attach(m2, r=4, alpha=8)


def test_only_adapter_parameters_get_gradients():
    ws = random_windows(4)
    m = T.load_base_model(); lora.attach(m, r=4, alpha=8); m.train()
    loss, _ = train_cycle.denoising_loss(m, train_cycle.batch_tensors(ws, np.arange(4)), torch.Generator().manual_seed(0), ContinualConfig())
    loss.backward()
    for n, p in m.named_parameters():
        assert (p.grad is not None) == p.requires_grad == (n.endswith(".A") or n.endswith(".B")), n


def test_l2_penalty_is_zero_at_the_previous_adapter():
    m = T.load_base_model(); lora.attach(m, r=4, alpha=8)
    prev = lora.adapter_state(m)
    assert float(train_cycle.l2_to_previous(m, prev, 0.5).detach()) == 0.0
    with torch.no_grad():
        next(iter(lora.lora_modules(m).values())).B.add_(1.0)
    assert float(train_cycle.l2_to_previous(m, prev, 0.5).detach()) > 0
    assert float(train_cycle.l2_to_previous(m, None, 0.5)) == 0.0


def _tree_hash(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def test_training_keeps_base_weights_and_protected_folders_unchanged(tmp_path):
    protected = [artifacts.MODEL_DIR, artifacts.ROOT / "notebooks"]
    before = [_tree_hash(p) for p in protected]
    cfg = ContinualConfig(max_epochs=2, patience=1, batch_windows=8, lora_r=4, lora_alpha=8)
    ds = random_windows(16)
    meta = train_cycle.train(ds, cfg, tmp_path / "a1", log=lambda *_: None)
    assert meta["base_weights_unchanged"] and meta["params"]["lora_parameters"] == 24576
    m = S.load_model(tmp_path / "a1")
    assert lora.state_digest(lora.base_state(m)) == lora.state_digest(torch.load(T.model_file()))
    # continue into v2 from v1, with the L2 penalty toward v1
    meta2 = train_cycle.train(ds, cfg, tmp_path / "a2", parent_adapter=tmp_path / "a1", parent_version="1.1.0", log=lambda *_: None)
    assert meta2["parent_version"] == "1.1.0" and meta2["base_weights_unchanged"]
    assert [_tree_hash(p) for p in protected] == before
    assert not any(str(tmp_path) in str(p) for p in protected)


@pytest.mark.skipif(not (DATA / "file.csv").exists(), reason="run `python -m behavior_agent.pipeline run --no-llm` first")
def test_errors_match_the_package_scorer_for_data_agent_users():
    """tokens.table_errors == behavior_agent.model_errors (BehaviorScorer's step 1) for employees unknown to the model."""
    from behavior_agent import scoring
    ev = T.load_events(DATA, "path_adapter_v1")
    ev = ev[ev["user"].isin(sorted(ev["user"].unique())[:2])]
    ref = scoring.scorer().errors(ev)
    tab = T.token_table(ev); m = T.load_base_model()
    e = T.table_errors(m, tab, batch=1)                                   # one window per forward pass: bit-exact
    assert len(e["rows"]) == len(tab) == len(ref["tokens"])
    assert (tab.tokens["event_id"].to_numpy() == ref["tokens"]["event_id"].astype(str).to_numpy()).all()
    assert np.array_equal(e["e_dim"], ref["e_dim"]) and np.array_equal(e["e_time"], ref["e_time"])
    eb = T.table_errors(m, tab)                                           # batched: float16 rounding noise only
    assert np.allclose(eb["e_dim"], ref["e_dim"], atol=1e-4, rtol=1e-2) and np.allclose(eb["e_time"], ref["e_time"], atol=1e-4)
