
"""Unified NVIDIA/Groq/Ollama LLM client: an ordered chain of models with automatic fallback."""

from __future__ import annotations

import logging
import os

import httpx

log = logging.getLogger("llm_client")


# Used when the configuration gives no backup models: the next NVIDIA model this API key can call.
DEFAULT_NVIDIA_BACKUP = ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b")
LAST_RESORT = ("ollama", "llama3.1:8b")                    # local model, no quota
# Reasoning models (NVIDIA Nemotron, Qwen) think before answering and the thinking counts against max_tokens: with
# 1536 a scenario plan could be cut off and come back empty. Only the tokens actually used are billed.
MAX_TOKENS = 8192


class LLMClient:
    """One model at a time from an ordered chain:
        primary -> backup models -> fallback -> local Ollama
    When the active model is rate-limited or unavailable (down, or not callable with this API key), the next model
    in the chain is used. Any other error (a mistake in the request) is raised."""

    def __init__(
        self,
        primary_provider="nvidia",
        primary_model="nvidia/nemotron-3-ultra-550b-a55b",
        fallback_provider="groq",
        fallback_model="qwen/qwen3.8-27b",
        temperature=0.7,
        backup_models=None,
    ):
        self.primary_provider = primary_provider.lower()
        self.primary_model = primary_model
        self.fallback_provider = fallback_provider.lower()
        self.fallback_model = fallback_model
        self.temperature = temperature

        if backup_models is None:
            backup_models = [DEFAULT_NVIDIA_BACKUP] if self.primary_provider == "nvidia" else []
        steps = [(self.primary_provider, primary_model)]
        steps += [self._step(b) for b in backup_models]
        steps += [(self.fallback_provider, fallback_model), LAST_RESORT]
        self.chain = []
        for step in steps:                                   # same model twice = tried once
            if step not in self.chain:
                self.chain.append(step)

        self.step_index = -1
        self.client = None
        self.provider = self.model = None
        self._advance(initial=True)

    @staticmethod
    def _step(b):
        """A backup model given as {"provider": ..., "model": ...} or (provider, model)."""
        if isinstance(b, dict):
            return (str(b["provider"]).lower(), b["model"])
        provider, model = b
        return (str(provider).lower(), model)

    @property
    def using_fallback(self):
        return self.step_index > 0

    def _advance(self, initial=False):
        """Activate the next model of the chain whose provider can be initialised (e.g. its API key is set)."""
        previous = None if initial else f"{self.provider}/{self.model}"
        while self.step_index + 1 < len(self.chain):
            self.step_index += 1
            self.provider, self.model = self.chain[self.step_index]
            try:
                self._init_provider(self.provider)
            except Exception as exc:
                log.warning("Cannot use %s/%s: %s", self.provider, self.model, exc)
                continue
            if previous:
                log.warning("Switching from %s to %s/%s", previous, self.provider, self.model)
            return
        raise RuntimeError("No LLM left in the chain: " + " -> ".join(f"{p}/{m}" for p, m in self.chain))

    def _init_provider(self, provider):
        if provider == "nvidia":
            from openai import OpenAI

            api_key = os.getenv("NVIDIA_API_KEY")
            if not api_key:
                raise ValueError("NVIDIA_API_KEY is missing.")

            self.client = OpenAI(
                api_key=api_key,
                base_url="https://integrate.api.nvidia.com/v1"
            )

        elif provider == "groq":
            from groq import Groq

            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError("GROQ_API_KEY is missing.")

            self.client = Groq(api_key=api_key)

        elif provider == "ollama":
            self.client = httpx.Client(timeout=180.0)

        else:
            raise ValueError(f"Unsupported provider: {provider}")

        log.info("Initialized %s with model %s", provider, self.model)

    def switch_to_fallback(self):
        """Move to the next model of the chain (kept for callers written for a single fallback)."""
        self._advance()

    @staticmethod
    def _is_rate_limit(error):
        message = str(error).lower()
        return any(term in message for term in (
            "429",
            "rate_limit",
            "ratelimit",
            "tokens per day",
            "tokens per minute",
            "tpm",
            "tpd",
            "otpm",
            "quota exceeded",
        ))

    @staticmethod
    def _is_unavailable(error):
        """The provider or its model is down (not a mistake in our request): use the fallback provider."""
        if getattr(error, "status_code", None) == 404:      # model listed but not callable with this API key
            return True
        message = str(error).lower()
        return any(term in message for term in (
            "degraded",
            "cannot be invoked",
            "unavailable",
            "overloaded",
            "502",
            "503",
            "504",
            "timed out",
            "timeout",
            "connection",
            "not found for account",   # NVIDIA lists the model but this API key may not call it (HTTP 404)
        ))

    def call(self, messages, tools=None, max_iterations=1):
        """Generate one LLM response with the active model; on a rate limit or an unavailable model, try the next
        model of the chain."""

        del max_iterations  # Retained for backward compatibility.

        while True:
            try:
                if self.provider in ("nvidia", "groq"):
                    call = self._call_nvidia if self.provider == "nvidia" else self._call_groq
                    result = call(messages, tools)
                    if result["finish_reason"] == "length" and not result["content"].strip() and not result["tool_calls"]:
                        raise RuntimeError(f"model unavailable for this request: answer cut off at {MAX_TOKENS} tokens")
                    return result
                if self.provider == "ollama":
                    return self._call_ollama(messages)
                raise RuntimeError(f"Unknown active provider: {self.provider}")
            except Exception as exc:
                if not (self._is_rate_limit(exc) or self._is_unavailable(exc)):
                    raise
                log.warning("%s/%s rate-limited or unavailable: %s", self.provider, self.model, exc)
                if self.step_index + 1 >= len(self.chain):
                    raise
                self._advance()

    def _call_nvidia(self, messages, tools=None):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": MAX_TOKENS,
        }

        if tools:
            kwargs["tools"] = [
                {"type": "function", "function": tool}
                for tool in tools
            ]
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**kwargs)

        usage = getattr(response, "usage", None)
        if usage:
            log.info(
                "NVIDIA tokens: prompt=%s completion=%s total=%s",
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
            )

        message = response.choices[0].message

        result = {
            "content": message.content or "",
            "tool_calls": [],
            "finish_reason": response.choices[0].finish_reason,
        }

        if message.tool_calls:
            import json

            for tc in message.tool_calls:
                result["tool_calls"].append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": json.loads(tc.function.arguments),
                })

        return result

    def _call_groq(self, messages, tools=None):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": MAX_TOKENS,
        }

        if tools:
            kwargs["tools"] = [
                {"type": "function", "function": tool}
                for tool in tools
            ]
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**kwargs)

        usage = getattr(response, "usage", None)
        if usage:
            log.info(
                "Groq tokens: prompt=%s completion=%s total=%s",
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
            )

        message = response.choices[0].message

        result = {
            "content": message.content or "",
            "tool_calls": [],
            "finish_reason": response.choices[0].finish_reason,
        }

        if message.tool_calls:
            import json

            for tc in message.tool_calls:
                result["tool_calls"].append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": json.loads(tc.function.arguments),
                })

        return result

    def _call_ollama(self, messages):
        prompt = "\n\n".join(
            f"{message['role']}: {message['content']}"
            for message in messages
        )

        response = self.client.post(
            "http://localhost:11434/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                },
            },
        )

        response.raise_for_status()
        data = response.json()

        return {
            "content": data.get("response", ""),
            "tool_calls": [],
            "finish_reason": "stop",
        }
