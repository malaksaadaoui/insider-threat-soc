
"""Unified NVIDIA/Groq/Ollama LLM client with automatic fallback."""

from __future__ import annotations

import logging
import os

import httpx

log = logging.getLogger("llm_client")


class LLMClient:

    def __init__(
        self,
        primary_provider="nvidia",
        primary_model="nvidia/nemotron-3-ultra-550b-a55b",
        fallback_provider="groq",
        fallback_model="qwen/qwen3.8-27b",
        temperature=0.7,
    ):
        self.primary_provider = primary_provider.lower()
        self.primary_model = primary_model
        self.fallback_provider = fallback_provider.lower()
        self.fallback_model = fallback_model
        self.temperature = temperature

        self.provider = self.primary_provider
        self.model = self.primary_model
        self.client = None
        self.using_fallback = False

        try:
            self._init_provider(self.provider)
        except Exception as exc:
            log.warning("Primary initialization failed: %s", exc)
            self.switch_to_fallback()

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
        if self.using_fallback:
            raise RuntimeError("Fallback provider already active.")

        log.warning(
            "Switching from %s to %s",
            self.provider,
            self.fallback_provider,
        )

        self.provider = self.fallback_provider
        self.model = self.fallback_model
        self.using_fallback = True
        self._init_provider(self.provider)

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
        ))

    def call(self, messages, tools=None, max_iterations=1):
        """Generate one LLM response. Automatically fallback on quota errors or when the provider is down."""

        del max_iterations  # Retained for backward compatibility.

        if self.provider == "nvidia":
            try:
                return self._call_nvidia(messages, tools)
            except Exception as exc:
                if not (self._is_rate_limit(exc) or self._is_unavailable(exc)):
                    raise

                log.warning("NVIDIA rate limit/quota reached or model unavailable: %s", exc)
                self.switch_to_fallback()
                return self.call(messages, tools)

        if self.provider == "groq":
            try:
                return self._call_groq(messages, tools)
            except Exception as exc:
                if not self._is_rate_limit(exc):
                    raise

                log.warning("Groq rate limit/quota reached: %s", exc)
                self.switch_to_fallback()
                return self._call_ollama(messages)

        if self.provider == "ollama":
            return self._call_ollama(messages)

        raise RuntimeError(f"Unknown active provider: {self.provider}")

    def _call_nvidia(self, messages, tools=None):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 1536,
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
            "max_tokens": 1536,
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
