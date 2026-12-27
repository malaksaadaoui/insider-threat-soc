"""LLM connection used by the Behavior Agent (red-event explanations, incident investigations):
NVIDIA -> Groq -> local Ollama, same providers/models as the Data Agent (data_agent/synthetic/llm_client.py).
The prompts and the code checks of each answer live with each use (event_explain.py, investigate.py)."""
from __future__ import annotations

import json
import logging
import re

from data_agent.synthetic.llm_client import LLMClient

log = logging.getLogger("behavior_agent.llm")

# The ultra model first; when it is not callable with this API key (or down), the next NVIDIA model, then Groq, then local.
NVIDIA_MODELS = [("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"), ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b")]
PROVIDERS = NVIDIA_MODELS + [("groq", "qwen/qwen3.8-27b"), ("ollama", "llama3.1:8b")]


class ReasoningLLM:
    # The NVIDIA and Groq models reason before answering and their hidden reasoning counts against max_tokens: with 4096
    # the whole budget went to reasoning and the JSON answer came back cut off (finish_reason "length"). 16384 leaves room.
    def __init__(self, providers=PROVIDERS, temperature: float = 0.1, max_tokens: int = 16384):
        self.providers, self.temperature, self.max_tokens = list(providers), temperature, max_tokens
        self.used = None

    def _call(self, provider: str, model: str, messages: list[dict]) -> str:
        c = LLMClient(primary_provider=provider, primary_model=model, fallback_provider=provider, fallback_model=model,
                      temperature=self.temperature, backup_models=[])
        if (c.provider, c.model) != (provider, model):          # e.g. API key missing: this step fails, the next one is tried
            raise RuntimeError(f"{provider}/{model} cannot be initialised")
        if provider in ("nvidia", "groq"):
            c.client = c.client.with_options(timeout=300.0, max_retries=2)
            kw = dict(model=model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens)
            try:
                r = c.client.chat.completions.create(response_format={"type": "json_object"}, **kw)
            except Exception as e:                      # some models refuse response_format: retry without it
                if "response_format" not in str(e).lower() and "json" not in str(e).lower():
                    raise
                r = c.client.chat.completions.create(**kw)
            ch = r.choices[0]
            if ch.finish_reason == "length":            # cut off: never repair a truncated answer, try the next provider
                raise RuntimeError(f"answer truncated at the token limit ({self.max_tokens} tokens incl. reasoning)")
            return ch.message.content or ""
        import httpx
        c.client = httpx.Client(timeout=1200.0)                 # local CPU inference of a long evidence pack is slow
        resp = c.client.post("http://localhost:11434/api/chat", json={"model": model, "messages": messages, "stream": False, "format": "json",
                                                                      "options": {"temperature": self.temperature, "num_ctx": 32768}})
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def complete(self, messages: list[dict]) -> tuple[str, str]:
        errors = []
        for provider, model in self.providers:
            try:
                out = self._call(provider, model, messages)
                self.used = f"{provider}:{model}"
                return out, self.used
            except Exception as e:
                errors.append(f"{provider}: {str(e)[:200]}")
                log.warning("LLM provider %s failed: %s", provider, str(e)[:200])
        raise RuntimeError("all LLM providers failed: " + " | ".join(errors))


def parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError("no JSON object in the answer")
    return json.loads(m.group(0))


FAST = [("groq", "openai/gpt-oss-120b"), ("groq", "qwen/qwen3.8-27b"), ("groq", "openai/gpt-oss-20b")]   # separate per-model limits
DAY_PROVIDERS = FAST + NVIDIA_MODELS + [("ollama", "llama3.1:8b")]


class DayLLM:
    """Fast Groq models first, one after the other (each has its own per-minute limit). When all of them are at their
    limit, WAIT and try again instead of falling back to the slow providers; other failures go to NVIDIA, then Ollama."""

    def __init__(self, waits=(10, 20, 40, 60), max_tokens: int = 8192):
        import threading
        self.fast = [ReasoningLLM(providers=[p], max_tokens=max_tokens) for p in FAST]
        self.slow = ReasoningLLM(providers=DAY_PROVIDERS[len(FAST):], max_tokens=max_tokens)
        self.waits, self.i, self.lock = waits, 0, threading.Lock()

    def complete(self, messages):
        import time
        for w in (*self.waits, None):
            limited = 0
            for _ in range(len(self.fast)):
                with self.lock:
                    r = self.fast[self.i % len(self.fast)]; self.i += 1
                try:
                    return r.complete(messages)
                except Exception as e:
                    if "per day" in str(e).lower() or "(TPD)" in str(e) or "(RPD)" in str(e):
                        with self.lock:                          # daily quota used up: waiting will not help today
                            if r in self.fast and len(self.fast) > 1:
                                self.fast.remove(r)
                    elif "429" in str(e) or "rate limit" in str(e).lower():
                        limited += 1
            if w is None or limited == 0 or limited < len(self.fast):
                break
            log.info("all fast models at their limit: waiting %ss", w); time.sleep(w)
        return self.slow.complete(messages)
