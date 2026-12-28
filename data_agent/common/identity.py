"""Account name -> user id. CERT ids look like 'ACM2278'. By default the Windows account name (upper case, no domain) is the id;
an optional JSON file {"jdoe": "ACM2278"} maps lab accounts to the ids you want in the dataset."""
from __future__ import annotations

import json
from pathlib import Path

from data_agent.common.envelope import UNKNOWN_USER

IGNORED_ACCOUNTS = {"SYSTEM", "LOCAL SERVICE", "NETWORK SERVICE", "ANONYMOUS LOGON", "-", ""}
IGNORED_PREFIXES = ("DWM-", "UMFD-")


class Identity:
    def __init__(self, map_path: str | Path | None = None) -> None:
        self.map = {}
        if map_path and Path(map_path).exists():
            self.map = {k.strip().upper(): v.strip().upper() for k, v in json.loads(Path(map_path).read_text(encoding="utf-8")).items()}

    def is_noise(self, name: str) -> bool:
        n = (name or "").strip().upper()
        return n in IGNORED_ACCOUNTS or n.endswith("$") or n.startswith(IGNORED_PREFIXES)

    def user_id(self, name: str | None) -> str:
        n = (name or "").strip().split("\\")[-1].split("/")[-1].upper()
        return self.map.get(n, n) if n else UNKNOWN_USER
