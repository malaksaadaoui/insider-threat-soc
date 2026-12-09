"""Behavior Agent LLM connection: reading the JSON answer (no LLM call here)."""
from cyberia.behavior_agent import llm


def test_parse_json_strips_reasoning():
    assert llm.parse_json('<think>x</think> ```json\n{"a": 1}\n```') == {"a": 1}
