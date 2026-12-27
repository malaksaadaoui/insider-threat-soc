"""Who is who: real (monitored by the Data Agent) or simulated (population / LLM generator), and their group.

origin   'real'      activity collected from a monitored person: may be used to calibrate other people's cards and,
                     later, to train the monthly adapter
         'simulated' activity produced by a generator (it has generator labels, or is the LLM agent's synthetic
                     employee): scored and reported like anyone, but never used to calibrate or train for real people
group    used as the starting card of a new employee (role or department); 'company' when nothing is configured

Optional file data/employees.json, for example:
    {"EMP001": {"group": "finance"}, "ALICE": {"group": "it", "origin": "real"}}
An entry may set the group; it may set origin only to 'simulated' for someone without labels, never the other way round
(an employee with generator labels is always simulated)."""
from __future__ import annotations

import json
from pathlib import Path

from behavior_agent import artifacts

REGISTRY_PATH = artifacts.ROOT / "data" / "employees.json"
SYNTHETIC_PREFIXES = ("SYNTH",)
DEFAULT_GROUP = "company"


def load_overrides(path: Path | None = None) -> dict:
    p = Path(path) if path else REGISTRY_PATH
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {str(k).strip().upper(): v for k, v in raw.items() if isinstance(v, dict)}


def registry(users, generated: set[str], path: Path | None = None) -> dict[str, dict]:
    over = load_overrides(path)
    gen = {str(u).strip().upper() for u in generated}
    out = {}
    for u in sorted({str(x).strip().upper() for x in users}):
        o = over.get(u, {})
        simulated = u in gen or u.startswith(SYNTHETIC_PREFIXES) or o.get("origin") == "simulated"
        out[u] = {"origin": "simulated" if simulated else "real", "group": str(o.get("group") or DEFAULT_GROUP)}
    return out
