"""File agent: monitors file access on removable storage.
Two modes:
1. 'watchdog': Real-time file system monitoring via Watchdog library (recommended)
2. 'eventlog': Windows Event Log monitoring (Security 4663 or Sysmon 11/23/26)

Mode is set in config.json via 'file_monitoring_mode'.
"""
from __future__ import annotations

import logging
import string
import threading
import time
from pathlib import Path

from data_agent.common.config import Config
from data_agent.common.identity import Identity
from data_agent.common.metrics import Metrics
from data_agent.common.parsers import Collapser, PathResolver, file_event, sysmon_file_event
from data_agent.common.spool import Spool

log = logging.getLogger("file")


def dos_device_map() -> dict[str, str]:
    """{'\\device\\harddiskvolume5': 'E:', ...} from QueryDosDeviceW. Windows only."""
    import ctypes
    buf, out = ctypes.create_unicode_buffer(1024), {}
    for letter in string.ascii_uppercase:
        if ctypes.windll.kernel32.QueryDosDeviceW(f"{letter}:", buf, 1024):
            out[buf.value.lower()] = f"{letter}:"
    return out


def has_recent_events(channel: str, event_ids: list[int], seconds: int = 300) -> bool:
    """Check if the log has recent events (last N seconds). Used to detect if a source is active."""
    try:
        import win32evtlog
        from data_agent.common.winlog import xpath_for
        query = win32evtlog.EvtQuery(channel, win32evtlog.EvtQueryChannelPath | win32evtlog.EvtQueryReverseDirection, xpath_for(event_ids))
        handles = win32evtlog.EvtNext(query, 1, 0, 0)
        if handles:
            from data_agent.common.parsers import parse_event_xml
            rec = parse_event_xml(win32evtlog.EvtRender(handles[0], win32evtlog.EvtRenderEventXml))
            age = (time.time() - rec["time"].timestamp())
            return age < seconds
    except Exception as e:
        log.debug("Could not check %s: %s", channel, e)
    return False


def run(cfg: Config, spool: Spool, metrics: Metrics, stop: threading.Event) -> None:
    """Main entry point. Delegates to watchdog or eventlog mode based on config."""
    mode = cfg.file_monitoring_mode
    
    if mode == "watchdog":
        log.info("File agent mode: Watchdog (real-time file system monitoring)")
        try:
            from data_agent.collectors import file_agent_watchdog
            file_agent_watchdog.run(cfg, spool, metrics, stop)
        except ImportError as e:
            log.error(f"Watchdog mode requires 'watchdog' package. Install with: pip install watchdog")
            log.error(f"Error: {e}")
            log.info("Falling back to eventlog mode")
            run_eventlog_mode(cfg, spool, metrics, stop)
    elif mode == "eventlog":
        log.info("File agent mode: Windows Event Log (Sysmon or Security)")
        run_eventlog_mode(cfg, spool, metrics, stop)
    else:
        log.error(f"Unknown file_monitoring_mode: {mode}")


def run_eventlog_mode(cfg: Config, spool: Spool, metrics: Metrics, stop: threading.Event) -> None:
    """Event log based monitoring (original implementation)."""
    import win32evtlog
    from data_agent.common.winlog import xpath_for
    from data_agent.common.parsers import parse_event_xml
    
    # Auto-detect best source: Check if Sysmon log exists first
    use_sysmon = False
    try:
        # Try to open Sysmon log - monitor Events 11 (FileCreate) and 23 (FileDelete)
        query = win32evtlog.EvtQuery("Microsoft-Windows-Sysmon/Operational", win32evtlog.EvtQueryChannelPath | win32evtlog.EvtQueryReverseDirection, xpath_for([11, 23, 26]))
        log.info("Sysmon Event log accessible. Using Sysmon Events 11, 23, 26 for file monitoring.")
        use_sysmon = True
    except Exception as e:
        log.warning(f"Sysmon Event log not accessible ({e}). Checking Security log for 4663...")
        if has_recent_events("Security", [4663], seconds=300):
            log.info("Security Event 4663 available. Using Security log for file monitoring.")
        else:
            log.warning("No recent 4663 events found. Will try anyway (events may be sparse).")
    
    log.info(f"File agent will monitor: {'Sysmon Events 11,23,26' if use_sysmon else 'Security Event 4663'}")
    
    ident, resolver, collapser = Identity(cfg.user_map_path), PathResolver(dos_device_map), Collapser(cfg.file_collapse_seconds)

    def handle(records):
        log.info(f"File agent received {len(records)} records from event log")
        events = []
        for rec in records:
            try:
                if use_sysmon:
                    ev, why = sysmon_file_event(rec, ident, collapser)
                else:
                    ev, why = file_event(rec, ident, resolver, collapser)
            except Exception as e:
                log.error("file record skipped: %s", e); metrics.inc("file.errors"); continue
            if ev:
                events.append(ev)
                log.info(f"File event captured: {ev.activity} - {ev.payload.get('path', 'unknown')}")
            else:
                log.warning(f"File record skipped: {why} - {rec.get('data', {}).get('TargetFilename', 'unknown')}")
                metrics.inc(f"file.skipped.{why}")
        spool.put(events)
        metrics.inc("file.collected", len(events))
        if events:
            metrics.touch("file")
        log.info(f"File agent processed: {len(events)} events kept, {len(records) - len(events)} skipped")

    if use_sysmon:
        channel, event_ids = "Microsoft-Windows-Sysmon/Operational", [11, 23, 26]  # FileCreate, FileDelete, FileDeleteDetected
    else:
        channel, event_ids = "Security", [4663]
    
    log.info(f"Starting file agent polling for {channel} events {event_ids}")
    
    # Use polling instead of subscription (EvtSubscribe fails with Sysmon)
    last_record_id = 0
    poll_interval = 2  # Poll every 2 seconds
    
    while not stop.is_set():
        try:
            # Query for new events (reverse order, get newest first)
            query = win32evtlog.EvtQuery(channel, win32evtlog.EvtQueryChannelPath | win32evtlog.EvtQueryReverseDirection, xpath_for(event_ids))
            
            # Get up to 100 events
            new_records = []
            try:
                handles = win32evtlog.EvtNext(query, 100, 0, 0)
                for h in handles:
                    try:
                        rec = parse_event_xml(win32evtlog.EvtRender(h, win32evtlog.EvtRenderEventXml))
                        # Only process events we haven't seen before
                        if rec["record_id"] > last_record_id:
                            new_records.append(rec)
                            last_record_id = max(last_record_id, rec["record_id"])
                    except Exception as e:
                        log.error("cannot parse event: %s", e)
            except Exception as e:
                # No more events or error
                pass
            
            # Process in chronological order (oldest first)
            if new_records:
                new_records.reverse()
                handle(new_records)
            
            # Poll every N seconds
            time.sleep(poll_interval)
            
        except Exception as e:
            log.error(f"File agent polling error: {e}")
            metrics.inc("file.errors")
            time.sleep(5)
