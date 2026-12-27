"""Windows event XML -> Event. Pure Python (no Windows API), so it is unit-tested on any OS.

Security-log events used:
  4624 logon, 4634 logoff, 4647 user-initiated logoff  -> modality "logon"
  4663 object access on removable storage             -> modality "file"
"""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Callable

from data_agent.common.envelope import Event, make_event_id
from data_agent.common.identity import Identity

NS = {"e": "http://schemas.microsoft.com/win/2004/08/events/event"}
INTERACTIVE_LOGON_TYPES = (2, 7, 10, 11)   # 2 interactive, 7 unlock, 10 remote interactive (RDP), 11 cached interactive.
_FRAC = re.compile(r"\.(\d+)")


def parse_system_time(s: str) -> datetime:
    """'2026-11-22T10:15:30.1234567Z' (7 digits) -> aware UTC datetime."""
    s = _FRAC.sub(lambda m: "." + (m.group(1) + "000000")[:6], s.strip()).replace("Z", "+00:00")
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def parse_event_xml(xml: str) -> dict:
    root = ET.fromstring(xml)
    sys_ = root.find("e:System", NS)
    return {
        "event_id": int(sys_.findtext("e:EventID", namespaces=NS)),
        "record_id": int(sys_.findtext("e:EventRecordID", namespaces=NS)),
        "channel": sys_.findtext("e:Channel", default="", namespaces=NS),
        "computer": sys_.findtext("e:Computer", default="", namespaces=NS),
        "time": parse_system_time(sys_.find("e:TimeCreated", NS).get("SystemTime")),
        "data": {d.get("Name"): (d.text or "") for d in root.findall("e:EventData/e:Data", NS) if d.get("Name")},
    }


def short_host(computer: str) -> str:
    return computer.split(".")[0].strip().upper()


class SessionDeduper:
    """Deduplicate logon/logoff events within a time window. Windows fires multiple events for one user action."""
    def __init__(self, cap: int = 20_000, window_seconds: float = 5.0) -> None:
        self.seen: OrderedDict = OrderedDict()
        self.cap = cap
        self.window = window_seconds

    def first_time(self, key, timestamp: float) -> bool:
        """Check if this is the first time seeing this (host, user, activity) within the time window."""
        if key in self.seen:
            prev_time = self.seen[key]
            # If within window, it's a duplicate
            if timestamp - prev_time < self.window:
                return False
        # Update timestamp and mark as seen
        self.seen[key] = timestamp
        if len(self.seen) > self.cap:
            self.seen.popitem(last=False)
        return True


def logon_event(rec: dict, identity: Identity, types=INTERACTIVE_LOGON_TYPES, dedup: SessionDeduper | None = None) -> tuple[Event | None, str]:
    """-> (Event or None, reason). reason is '' when kept, otherwise why the record was skipped (counted by the agent)."""
    eid, d = rec["event_id"], rec["data"]
    if eid == 4624:
        name, dom, activity, sid = d.get("TargetUserName"), d.get("TargetDomainName"), "Logon", d.get("TargetLogonId", "")
        # Some unlock events (LogonType=7) populate TargetUserName as "-"; fall back to SubjectUserName.
        if (name or "").strip() in ("-", ""):
            name, dom = d.get("SubjectUserName"), d.get("SubjectDomainName")
    elif eid == 4634:
        name, dom, activity, sid = d.get("TargetUserName"), d.get("TargetDomainName"), "Logoff", d.get("TargetLogonId", "")
    elif eid == 4647:
        name, dom, activity, sid = d.get("SubjectUserName"), d.get("SubjectDomainName"), "Logoff", d.get("SubjectLogonId", "")
    else:
        return None, "not_a_logon_event"
    if identity.is_noise(name):
        return None, "noise_account"
    ltype = int(d["LogonType"]) if str(d.get("LogonType", "")).isdigit() else None
    if eid in (4624, 4634) and ltype not in types:
        return None, "non_interactive_logon_type"
    host = short_host(rec["computer"])
    
    # Deduplicate: Windows fires 2-3 events per user action (different logon_id handles for the same session).
    # Key on (host, user, activity) with a 5-second window — duplicates are always within milliseconds.
    if dedup is not None:
        dedup_key = (host, identity.user_id(name), activity)
        if not dedup.first_time(dedup_key, rec["time"].timestamp()):
            return None, "duplicate_within_window"
    
    ev = Event(event_id=make_event_id("win", rec["channel"], host, rec["record_id"], rec["time"].isoformat()), modality="logon", host=host,
               user=identity.user_id(name), ts_utc=rec["time"], activity=activity, source=f"win:{rec['channel']}:{eid}",
               payload={"win_event_id": eid, "domain": dom, "logon_type": ltype, "logon_id": sid, "ip": d.get("IpAddress"),
                        "workstation": d.get("WorkstationName"), "record_id": rec["record_id"]})
    return ev, ""


# ---------------------------------------------------------------- file (4663)
READ_DATA, WRITE_DATA, APPEND_DATA, DELETE = 0x1, 0x2, 0x4, 0x10000
_NT_PREFIX = re.compile(r"^\\Device\\HarddiskVolume\d+", re.I)


def access_activity(mask: int) -> str | None:
    """Access mask -> CERT-style activity. Masks that are only attribute reads / synchronise are noise (None).
    Priority: Delete > Write > Read. This handles composite masks where multiple flags are set."""
    # Check DELETE first (highest priority)
    if mask & DELETE:
        return "File Delete"
    # Check WRITE or APPEND (medium priority)
    if mask & (WRITE_DATA | APPEND_DATA):
        return "File Write"
    # Check READ (lowest priority among meaningful operations)
    if mask & READ_DATA:
        return "File Open"
    # No meaningful file operation flags - just attribute/sync access
    return None


class PathResolver:
    """`\\Device\\HarddiskVolume5\\x.doc` -> `E:\\x.doc`. dos_map() returns {'\\device\\harddiskvolume5': 'E:'}; it is rebuilt on a miss
    because a USB stick gets a new volume number every time it is plugged in."""
    def __init__(self, dos_map: Callable[[], dict[str, str]]) -> None:
        self._provider, self._map = dos_map, {}

    def to_dos(self, name: str) -> tuple[str, str]:
        """-> (dos_path, drive_letter or '')"""
        m = _NT_PREFIX.match(name)
        if not m:
            drive = name[:2] if re.match(r"^[A-Za-z]:", name) else ""
            return name, drive.upper()
        key = m.group(0).lower()
        if key not in self._map:
            self._map = {k.lower(): v for k, v in self._provider().items()}
        drive = self._map.get(key, "")
        return (drive + name[m.end():] if drive else name), drive.upper()


class Collapser:
    """4663 is chatty (one open can fire several events). Identical (user, path, kind) inside `seconds` count once."""
    def __init__(self, seconds: float = 1.0, cap: int = 20_000) -> None:
        self.seconds, self.last, self.cap = seconds, OrderedDict(), cap

    def is_repeat(self, key, t: float) -> bool:
        prev = self.last.get(key)
        self.last[key] = t
        self.last.move_to_end(key)
        if len(self.last) > self.cap:
            self.last.popitem(last=False)
        return prev is not None and (t - prev) < self.seconds


def file_event(rec: dict, identity: Identity, resolver: PathResolver, collapser: Collapser | None = None) -> tuple[Event | None, str]:
    d = rec["data"]
    if rec["event_id"] != 4663:
        return None, "not_a_file_event"
    if d.get("ObjectType", "File") != "File":
        return None, "not_a_file_object"
    name = d.get("SubjectUserName")
    if identity.is_noise(name):
        return None, "noise_account"
    try:
        mask = int(d.get("AccessMask", "0"), 16)
    except ValueError:
        return None, "bad_access_mask"
    activity = access_activity(mask)
    if activity is None:
        return None, "attribute_only_access"
    path, drive = resolver.to_dos(d.get("ObjectName", "").strip())
    if not path:
        return None, "empty_path"
    host, user = short_host(rec["computer"]), identity.user_id(name)
    if collapser is not None and collapser.is_repeat((host, user, path.lower(), activity), rec["time"].timestamp()):
        return None, "collapsed_repeat"
    proc = d.get("ProcessName", "")
    ev = Event(event_id=make_event_id("win", rec["channel"], host, rec["record_id"], rec["time"].isoformat()), modality="file", host=host, user=user,
               ts_utc=rec["time"], activity=activity, source="win:Security:4663",
               payload={"path": path, "raw_object_name": d.get("ObjectName", ""), "drive": drive, "access_mask": f"0x{mask:x}",
                        "process": proc.split("\\")[-1].lower(), "process_path": proc, "handle_id": d.get("HandleId"),
                        "to_removable": activity == "File Write", "from_removable": activity == "File Open",
                        "record_id": rec["record_id"]})
    return ev, ""


# ---------------------------------------------------------------- Sysmon Event 11 (FileCreate) alternative
REMOVABLE_DRIVES = re.compile(r"^[D-Z]:\\", re.I)  # Typically C: is system, D: and above are removable


def sysmon_file_event(rec: dict, identity: Identity, collapser: Collapser | None = None) -> tuple[Event | None, str]:
    """Sysmon Events 11 (FileCreate), 23 (FileDelete), 26 (FileDeleteDetected) -> Event(modality='file')."""
    d = rec["data"]
    event_id = rec["event_id"]
    
    # Support Events 11, 23, 26
    if event_id not in (11, 23, 26):
        return None, "not_sysmon_file_event"
    
    path = d.get("TargetFilename", "").strip()
    if not path or not REMOVABLE_DRIVES.match(path):
        return None, "not_removable_drive"
    
    # Sysmon gives domain\user format
    user_raw = d.get("User", "")
    if "\\" in user_raw:
        user_raw = user_raw.split("\\")[-1]
    
    if identity.is_noise(user_raw):
        return None, "noise_account"
    
    host = short_host(rec["computer"])
    user = identity.user_id(user_raw)
    
    # Map Sysmon event to activity
    if event_id == 11:
        activity = "File Copy"  # FileCreate = file copied to USB
        source = "sysmon:FileCreate:11"
    elif event_id in (23, 26):
        activity = "File Delete"  # FileDelete or FileDeleteDetected
        source = f"sysmon:FileDelete:{event_id}"
    
    if collapser is not None and collapser.is_repeat((host, user, path.lower(), activity), rec["time"].timestamp()):
        return None, "collapsed_repeat"
    
    proc = d.get("Image", "")
    drive = path[:2] if len(path) >= 2 and path[1] == ":" else ""
    
    ev = Event(event_id=make_event_id("sysmon", rec["channel"], host, rec["record_id"], rec["time"].isoformat()), 
               modality="file", host=host, user=user, ts_utc=rec["time"], activity=activity, 
               source=source,
               payload={"path": path, "drive": drive, "process": proc.split("\\")[-1].lower(), 
                       "process_path": proc, "to_removable": event_id == 11, "from_removable": False,
                       "record_id": rec["record_id"], "creation_utc": d.get("CreationUtcTime", "")})
    return ev, ""
