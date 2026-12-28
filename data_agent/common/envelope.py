"""Common event envelope shared by every agent, the spool, the server and the exporter."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SCHEMA_VERSION = 1
AGENT_VERSION = "0.1.0"
Modality = Literal["logon", "device", "file", "email", "http"]
ACTIVITIES = {"logon": {"Logon", "Logoff"}, "device": {"Connect", "Disconnect"}}   # file/email/http: free text, checked non-empty
UNKNOWN_USER = "<UNKNOWN>"


def make_event_id(*parts: Any) -> str:
    """Deterministic id: the same source record always gives the same id, so re-sending it is harmless (server dedups on it)."""
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:32]


class Event(BaseModel):
    schema_version: int = SCHEMA_VERSION
    event_id: str = Field(min_length=8)
    modality: Modality
    host: str                      # PC name, upper case (CERT `pc`)
    user: str                      # account id without domain, upper case (CERT `user`)
    ts_utc: datetime               # when it happened, always UTC
    activity: str                  # Logon/Logoff, Connect/Disconnect, File Open/Write/Copy/Delete ...
    source: str                    # e.g. "win:Security:4624", "wmi:Win32_VolumeChangeEvent"
    payload: dict[str, Any] = Field(default_factory=dict)
    agent_version: str = AGENT_VERSION
    collected_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("host", "user", mode="before")
    @classmethod
    def _norm_id(cls, v: Any) -> str:
        v = str(v).strip().upper()
        if not v:
            raise ValueError("must not be empty")
        return v

    @field_validator("activity", "source", mode="before")
    @classmethod
    def _non_empty(cls, v: Any) -> str:
        v = str(v).strip()
        if not v:
            raise ValueError("must not be empty")
        return v

    @field_validator("ts_utc", "collected_at_utc")
    @classmethod
    def _to_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("timestamp must carry a time zone (UTC expected); naive times are refused")
        return v.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _check_activity(self) -> "Event":
        allowed = ACTIVITIES.get(self.modality)
        if allowed and self.activity not in allowed:
            raise ValueError(f"activity '{self.activity}' not allowed for {self.modality}: {sorted(allowed)}")
        return self
