"""LLM model chain (data_agent/synthetic/llm_client.py): primary -> backup models -> fallback -> local Ollama.
No network: providers are replaced by fakes."""
from __future__ import annotations

import pytest

from data_agent.synthetic import llm_client as L


class NotFound(Exception):
    status_code = 404


def make(monkeypatch, behaviour: dict, missing_keys=(), **kw):
    """behaviour[(provider, model)] = exception to raise, or None to answer."""
    calls = []

    def init(self, provider):
        if provider in missing_keys:
            raise ValueError(f"{provider.upper()}_API_KEY is missing.")
        self.client = object()

    def answer(self, messages, tools=None):
        key = (self.provider, self.model)
        calls.append(key)
        err = behaviour.get(key)
        if err:
            raise err
        return {"content": f"answer from {key[1]}", "tool_calls": [], "finish_reason": "stop"}

    monkeypatch.setattr(L.LLMClient, "_init_provider", init)
    monkeypatch.setattr(L.LLMClient, "_call_nvidia", answer)
    monkeypatch.setattr(L.LLMClient, "_call_groq", answer)
    monkeypatch.setattr(L.LLMClient, "_call_ollama", lambda self, m: answer(self, m))
    return L.LLMClient(**kw), calls


ULTRA = ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b")
SUPER = ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b")
GROQ = ("groq", "qwen/qwen3.8-27b")
CFG = dict(primary_provider="nvidia", primary_model=ULTRA[1], fallback_provider="groq", fallback_model=GROQ[1],
           backup_models=[{"provider": "nvidia", "model": SUPER[1]}])


def test_chain_order_is_primary_backups_fallback_then_local(monkeypatch):
    c, _ = make(monkeypatch, {}, **CFG)
    assert c.chain == [ULTRA, SUPER, GROQ, L.LAST_RESORT]


def test_ultra_used_when_available(monkeypatch):
    c, calls = make(monkeypatch, {}, **CFG)
    assert c.call([{"role": "user", "content": "x"}])["content"] == f"answer from {ULTRA[1]}"
    assert calls == [ULTRA] and not c.using_fallback


def test_ultra_not_callable_goes_to_next_nvidia_model_before_groq(monkeypatch):
    c, calls = make(monkeypatch, {ULTRA: NotFound("Error code: 404")}, **CFG)
    assert c.call([{"role": "user", "content": "x"}])["content"] == f"answer from {SUPER[1]}"
    assert calls == [ULTRA, SUPER] and c.using_fallback


def test_both_nvidia_rate_limited_then_groq(monkeypatch):
    c, calls = make(monkeypatch, {ULTRA: NotFound("404"), SUPER: Exception("429 rate_limit")}, **CFG)
    assert c.call([{"role": "user", "content": "x"}])["content"] == f"answer from {GROQ[1]}"
    assert calls == [ULTRA, SUPER, GROQ]


def test_groq_rate_limited_reaches_local_ollama(monkeypatch):
    errs = {ULTRA: NotFound("404"), SUPER: NotFound("404"), GROQ: Exception("429 tokens per day")}
    c, calls = make(monkeypatch, errs, **CFG)
    assert c.call([{"role": "user", "content": "x"}])["content"] == "answer from llama3.1:8b"
    assert calls == [ULTRA, SUPER, GROQ, L.LAST_RESORT]


def test_request_mistake_is_raised_not_hidden_by_fallback(monkeypatch):
    c, calls = make(monkeypatch, {ULTRA: ValueError("invalid message format")}, **CFG)
    with pytest.raises(ValueError):
        c.call([{"role": "user", "content": "x"}])
    assert calls == [ULTRA]


def test_missing_nvidia_key_starts_on_groq(monkeypatch):
    c, calls = make(monkeypatch, {}, missing_keys=("nvidia",), **CFG)
    assert (c.provider, c.model) == GROQ
    c.call([{"role": "user", "content": "x"}])
    assert calls == [GROQ]


def test_default_backup_is_next_nvidia_model(monkeypatch):
    kw = {k: v for k, v in CFG.items() if k != "backup_models"}
    c, _ = make(monkeypatch, {}, **kw)
    assert c.chain[:3] == [ULTRA, L.DEFAULT_NVIDIA_BACKUP, GROQ]
