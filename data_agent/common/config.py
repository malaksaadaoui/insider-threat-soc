from __future__ import annotations

import json
import socket
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    server_url: str = "http://127.0.0.1:8000"
    token: str = ""
    host: str | None = None                                  # default: this PC's name
    spool_path: str = "C:/ProgramData/InsiderAgent/spool.db"
    bookmark_dir: str = "C:/ProgramData/InsiderAgent/bookmarks"
    spool_max_rows: int = 200_000
    agents: list = field(default_factory=lambda: ["logon", "device", "file"])
    logon_types: list = field(default_factory=lambda: [2, 10, 11])
    start_from: str = "now"                                  # first run only: "now" or "oldest" (older records in the Security log)
    file_collapse_seconds: float = 1.0
    user_map_path: str | None = None                         # optional {"account": "CERT-style id"} JSON
    watched_paths: list = field(default_factory=list)        # paths to monitor with Watchdog (empty = removable drives only)
    file_monitoring_mode: str = "watchdog"                   # "watchdog" (real-time) or "eventlog" (Sysmon/Security)
    track_file_opens: bool = False                           # if True, also track file opens via Windows Event Log (requires audit policy)
    mailpit_url: str = "http://localhost:8025"               # Mailpit API endpoint for email monitoring
    agentic_config: dict = field(default_factory=dict)       # agentic agent configuration
    population_config: dict = field(default_factory=dict)    # simulated employee population (data_agent/synthetic/population_agent.py)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        if unknown := set(raw) - known:
            raise SystemExit(f"unknown config keys: {sorted(unknown)}")
        cfg = cls(**raw)
        cfg.host = (cfg.host or socket.gethostname()).split(".")[0].upper()
        if not cfg.token:
            raise SystemExit("config: 'token' is empty")
        if cfg.start_from not in ("now", "oldest"):
            raise SystemExit("config: start_from must be 'now' or 'oldest'")
        if cfg.file_monitoring_mode not in ("watchdog", "eventlog"):
            raise SystemExit("config: file_monitoring_mode must be 'watchdog' or 'eventlog'")
        return cfg
