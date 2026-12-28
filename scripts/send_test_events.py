#!/usr/bin/env python
"""Generate and send test events to the server without needing the Windows agents.
Useful for testing the full pipeline on any OS, or testing before the agent is set up.

Usage:
    python scripts/send_test_events.py --server http://localhost:8000 --token test-token --count 10
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from random import choice, randint

import sys
from pathlib import Path

import httpx

# Add parent directory to path so we can import agent module
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_agent.common.envelope import Event, make_event_id


def make_test_logon_event(host: str, user: str, age_minutes: int = 0) -> Event:
    """Create a fake logon event."""
    ts = datetime.now(timezone.utc) - timedelta(minutes=age_minutes)
    activity = choice(["Logon", "Logoff"])
    return Event(
        event_id=make_event_id("test", host, user, activity, ts.isoformat()),
        modality="logon",
        host=host,
        user=user,
        ts_utc=ts,
        activity=activity,
        source="test:synthetic",
        payload={"domain": "ACME", "logon_type": 2, "workstation": "PC-123"},
    )


def make_test_device_event(host: str, user: str, age_minutes: int = 0) -> Event:
    """Create a fake device event (USB plug/unplug)."""
    ts = datetime.now(timezone.utc) - timedelta(minutes=age_minutes)
    activity = choice(["Connect", "Disconnect"])
    return Event(
        event_id=make_event_id("test", host, user, activity, ts.isoformat()),
        modality="device",
        host=host,
        user=user,
        ts_utc=ts,
        activity=activity,
        source="test:synthetic",
        payload={
            "drive": f"{choice('DEFGHIJ')}:",
            "drive_type": 2,
            "volume_name": "USB Drive",
            "removable": True,
            "interface": "USB",
        },
    )


def make_test_file_event(host: str, user: str, age_minutes: int = 0) -> Event:
    """Create a fake file event."""
    ts = datetime.now(timezone.utc) - timedelta(minutes=age_minutes)
    activity = choice(["File Open", "File Write", "File Copy", "File Delete"])
    return Event(
        event_id=make_event_id("test", host, user, activity, ts.isoformat()),
        modality="file",
        host=host,
        user=user,
        ts_utc=ts,
        activity=activity,
        source="test:synthetic",
        payload={
            "path": f"E:\\test_file_{randint(1000, 9999)}.txt",
            "drive": "E:",
            "process": choice(["explorer.exe", "notepad.exe", "cmd.exe"]),
            "to_removable": activity == "File Copy",
            "from_removable": False,
        },
    )


def send_events(
    server_url: str, token: str, events: list[Event]
) -> tuple[int, int, int]:
    """Send events to server. Returns (received, inserted, rejected)."""
    headers = {"Authorization": f"Bearer {token}"}
    body = {
        "events": [json.loads(e.model_dump_json()) for e in events]
    }
    r = httpx.post(
        f"{server_url.rstrip('/')}/ingest",
        json=body,
        headers=headers,
        timeout=10.0,
    )
    r.raise_for_status()
    reply = r.json()
    return reply["received"], reply["inserted"], len(reply.get("rejected", []))


def get_stats(server_url: str, token: str) -> dict:
    """Get current stats from server."""
    headers = {"Authorization": f"Bearer {token}"}
    r = httpx.get(
        f"{server_url.rstrip('/')}/stats",
        headers=headers,
        timeout=10.0,
    )
    r.raise_for_status()
    return r.json()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--server", default="http://localhost:8000", help="Server URL"
    )
    ap.add_argument(
        "--token",
        default="test-token-change-this-in-production",
        help="Bearer token",
    )
    ap.add_argument(
        "--count",
        type=int,
        default=15,
        help="Number of test events to generate",
    )
    ap.add_argument(
        "--host",
        default="TESTPC-001",
        help="Host name for test events",
    )
    ap.add_argument(
        "--user",
        default="TESTUSER",
        help="User name for test events",
    )
    ap.add_argument(
        "--show-stats",
        action="store_true",
        help="Show server stats after sending",
    )
    a = ap.parse_args()

    print("=" * 60)
    print("Insider Agent - Test Event Generator")
    print("=" * 60)
    print()

    # Generate test events
    print(f"Generating {a.count} test events...")
    events = []
    for i in range(a.count):
        age = randint(0, 60)  # Random age 0-60 minutes
        mod = choice(["logon", "device", "file"])
        if mod == "logon":
            events.append(make_test_logon_event(a.host, a.user, age))
        elif mod == "device":
            events.append(make_test_device_event(a.host, a.user, age))
        else:
            events.append(make_test_file_event(a.host, a.user, age))

    # Show what we're sending
    mods = {}
    for e in events:
        mods[e.modality] = mods.get(e.modality, 0) + 1
    print(f"  Generated: {', '.join(f'{m}={mods[m]}' for m in sorted(mods))}")
    print()

    # Send to server
    print(f"Sending to {a.server}...")
    try:
        received, inserted, rejected = send_events(a.server, a.token, events)
        print(
            f"  ✅ Sent: received={received}, inserted={inserted}, rejected={rejected}"
        )
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        sys.exit(1)

    # Show stats
    if a.show_stats:
        print()
        print("Server stats after send:")
        try:
            stats = get_stats(a.server, a.token)
            print(f"  Total events: {stats['total_events']}")
            for m in stats["by_modality_host"]:
                print(
                    f"    {m['modality']}: {m['host']} = {m['events']} events"
                )
        except Exception as e:
            print(f"  ❌ Could not get stats: {e}")

    print()
    print("✅ Done!")
