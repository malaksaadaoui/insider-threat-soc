"""Risk of ONE employee at a time t, from their evidence (red events), and the trigger. Pure functions, deterministic.

Evidence item: {"module", "event_id", "t" (seconds), "day", "c" (contribution), "rel" (reliability), "keys", "sig"}.

  1. repeats count less: the k-th red event with the same signature (source + what the model found most strange) weighs
     1 / (1 + decayed number of earlier ones) -> a harmless habit does not pile up; after a long quiet time it counts again
  2. decay: weight x 0.5 ** (age / half-life), on two clocks (short: hours, long: days) -> no fixed window
  3. linked events form ONE piece of evidence (a cluster): same key (links.py), close in time, or the daily summary with
     the events of its day. Inside a cluster each source counts once (its strongest event); different sources add up with
     falling weights 1, 1/2, 1/3 ... -> correlated events are not double counted, several sources still say more than one
  4. risk = sum over clusters
Trigger: A one very rare and reliable event · B long risk >= accumulated · C a cluster of several sources whose short risk
>= pattern_short. States: NORMAL < MONITORING < SUSPICIOUS < INVESTIGATING (an open incident).

Risk score 0-100 (what the administrator sees): pressure = how close the employee is to the nearest of A, B, C (1.0 = that
condition is met). score = 90 x pressure up to the line (straight: half way = 45), then 90 + 10 x (1 - 10^-(pressure-1)),
rounded down -> a condition met <=> score >= 90 (ALERT_AT). pressure 0.3 -> 27, 0.5 -> 45, 1 -> 90, 2 -> 99.
It only re-states the risk; it is not a probability of an attack."""
from __future__ import annotations

STATES = ("NORMAL", "MONITORING", "SUSPICIOUS", "INVESTIGATING")


def half_lives(pol: dict) -> tuple[float, float]:
    c = pol["clocks"]
    return c["short_half_life_hours"] * 3600.0, c["long_half_life_days"] * 86400.0


def damping(items: list[dict], pol: dict) -> None:
    """Sets item["w"] (repeat weight). Items must be sorted by t."""
    _, hl = half_lives(pol)
    last: dict = {}
    for it in items:
        prev = last.setdefault(it["sig"], [])
        k = 1.0 + sum(0.5 ** ((it["t"] - tj) / hl) for tj in prev if tj <= it["t"])
        it["w"] = 1.0 / k
        prev.append(it["t"])


def eff(it: dict, t: float, hl: float) -> float:
    if it["t"] > t:
        return 0.0
    return it["c"] * it["rel"] * it.get("w", 1.0) * 0.5 ** ((t - it["t"]) / hl)


def _clusters(alive: list[dict], pol: dict) -> list[list[int]]:
    n = len(alive)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    def join(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    first_key, first_day = {}, {}
    near = pol["linking"]["near_hours"] * 3600.0
    order = sorted(range(n), key=lambda i: alive[i]["t"])
    prev = None
    for i in order:
        it = alive[i]
        for k in it["keys"]:
            if k in first_key:
                join(first_key[k], i)
            else:
                first_key[k] = i
        if it["module"] != "volume":
            if prev is not None and it["t"] - alive[prev]["t"] <= near:
                join(prev, i)
            prev = i
        dk = "day:" + it["day"]
        if dk in first_day:
            if it["module"] == "volume" or alive[first_day[dk]]["module"] == "volume":
                join(first_day[dk], i)
        else:
            first_day[dk] = i
    # a daily summary joins every event of its day, whatever came first
    vol_days = {alive[i]["day"]: i for i in range(n) if alive[i]["module"] == "volume"}
    for i in range(n):
        if alive[i]["day"] in vol_days:
            join(vol_days[alive[i]["day"]], i)
    groups: dict = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _value(members: list[dict], t: float, hl: float) -> float:
    best: dict = {}
    for it in members:
        best[it["module"]] = max(best.get(it["module"], 0.0), eff(it, t, hl))
    return sum(v / (r + 1) for r, v in enumerate(sorted(best.values(), reverse=True)))


def assess(items: list[dict], t: float, pol: dict) -> dict:
    """Risk at time t. items: the employee's evidence (sorted by t, with "w" set), excluded ones already removed."""
    hs, hl = half_lives(pol)
    alive = [it for it in items if it["t"] <= t and eff(it, t, hl) >= pol["linking"]["alive_weight"]]
    clusters = []
    for g in _clusters(alive, pol):
        mem = [alive[i] for i in g]
        clusters.append({"members": [(m["module"], m["event_id"]) for m in mem], "modules": sorted({m["module"] for m in mem}),
                         "short": _value(mem, t, hs), "long": _value(mem, t, hl), "last_t": max(m["t"] for m in mem)})
    clusters.sort(key=lambda c: -c["long"])
    return {"short": round(sum(c["short"] for c in clusters), 4), "long": round(sum(c["long"] for c in clusters), 4),
            "clusters": clusters, "alive": alive, "t": t}


ALERT_AT = 90


def pressure(a: dict, pol: dict) -> float:
    """How close to an incident: the largest of long / accumulated (B), short of a linked group of several sources /
    pattern_short (C), and the fading weight of one reliable event / critical (A)."""
    tr = pol["trigger"]
    p = a["long"] / tr["accumulated"]
    for c in a["clusters"]:
        if len(c["modules"]) >= tr["pattern_min_sources"]:
            p = max(p, c["short"] / tr["pattern_short"])
    if tr["critical"] < 1e8:
        hs = half_lives(pol)[0]
        for it in a["alive"]:
            if it["rel"] >= tr["critical_min_reliability"] and it["t"] <= a["t"]:
                p = max(p, it["c"] * it["rel"] * 0.5 ** ((a["t"] - it["t"]) / hs) / tr["critical"])
    return round(p, 4)


def score100(p: float) -> int:
    import math
    p = max(p, 0.0)
    v = 90.0 * p if p < 1.0 else 90.0 + 10.0 * (1.0 - 10.0 ** (-(p - 1.0)))
    return max(0, min(100, int(math.floor(v + 1e-9))))


def cluster_of(a: dict, key: tuple) -> dict | None:
    return next((c for c in a["clusters"] if key in c["members"]), None)


def decide(a: dict, new: dict | None, pol: dict, has_open: bool) -> dict:
    """Conditions met at this moment (because of the new evidence `new`, if any) and the resulting state."""
    tr = pol["trigger"]
    met = []
    cl = cluster_of(a, (new["module"], new["event_id"])) if new else None
    if new and new["c"] * new["rel"] >= tr["critical"] and new["rel"] >= tr["critical_min_reliability"]:
        met.append({"condition": "A", "why": f"one very rare, reliable event (weight {new['c'] * new['rel']:.2f} >= {tr['critical']})",
                    "members": cl["members"] if cl else [(new["module"], new["event_id"])]})
    if a["long"] >= tr["accumulated"]:
        hl = half_lives(pol)[1]
        mem = [(it["module"], it["event_id"]) for it in a["alive"] if eff(it, a["t"], hl) >= 0.05]
        met.append({"condition": "B", "why": f"accumulated risk {a['long']:.2f} >= {tr['accumulated']}", "members": mem})
    if cl and len(cl["modules"]) >= tr["pattern_min_sources"] and cl["short"] >= tr["pattern_short"]:
        met.append({"condition": "C", "why": f"linked suspicious events from {len(cl['modules'])} sources ({', '.join(cl['modules'])}), "
                    f"short risk {cl['short']:.2f} >= {tr['pattern_short']}", "members": cl["members"]})
    if met or has_open:
        state = "INVESTIGATING"
    elif a["long"] >= tr["suspicious_share"] * tr["accumulated"] or any(len(c["modules"]) >= tr["pattern_min_sources"] for c in a["clusters"]):
        state = "SUSPICIOUS"
    elif a["long"] >= tr["monitoring"]:
        state = "MONITORING"
    else:
        state = "NORMAL"
    return {"met": met, "state": state}
