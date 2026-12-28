"""From a scored event to evidence: rarity, contribution, reliability. Pure functions (no file, no LLM).

Rarity is NOT a probability of attack: it says how rare such a surprise is among the model's normal CERT tokens of the
same source (event_risk = the model's own percentile, calibrated on 21.9 million tokens). Only red events (surprise at or
above the fixed limit of their source) are evidence; the rest contribute 0."""
from __future__ import annotations

import math


def _f(v, default=0.0) -> float:
    try:
        v = float(v)
        return default if v != v else v
    except (TypeError, ValueError):
        return default


def rarity(event_risk, pol: dict) -> float:
    return max(1.0 - _f(event_risk), pol["contribution"]["floor_rarity"])


def contribution(alert, event_risk, pol: dict) -> float:
    """0 for a normal event. A red event: 1 + how many times 10 rarer than the base rarity (1 in 1000)."""
    if int(_f(alert)) != 1:
        return 0.0
    base = pol["contribution"]["base_rarity"]
    return round(1.0 + max(0.0, math.log10(base / rarity(event_risk, pol))), 4)


def reliability(card_source, provisional, pol: dict) -> float:
    rel = pol["reliability"]
    c = str(card_source or "")
    if c in ("personal", "card of the last nightly run"):
        r = rel["personal"]
    elif c == "group":
        r = rel["group"]
    else:
        r = rel["start scale"]
    if str(provisional).lower() in ("true", "1", "1.0"):
        r = min(r, rel["provisional"])
    return r
