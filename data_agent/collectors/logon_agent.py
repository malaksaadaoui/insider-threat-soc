"""Logon agent: Security log 4624 / 4634 / 4647 -> Event(modality='logon'). Uses polling instead of subscriptions."""
from __future__ import annotations

import logging
import threading
import time

from data_agent.common.config import Config
from data_agent.common.identity import Identity
from data_agent.common.metrics import Metrics
from data_agent.common.parsers import SessionDeduper, logon_event
from data_agent.common.spool import Spool

log = logging.getLogger("logon")


def run(cfg: Config, spool: Spool, metrics: Metrics, stop: threading.Event) -> None:
    import win32evtlog
    from data_agent.common.winlog import xpath_for
    from data_agent.common.parsers import parse_event_xml
    
    ident, dedup = Identity(cfg.user_map_path), SessionDeduper()
    
    channel, event_ids = "Security", [4624, 4634]
    log.info(f"Logon agent will monitor: {channel} events {event_ids}")
    log.info(f"Starting logon agent polling")

    def handle(records):
        log.info(f"Logon agent received {len(records)} records from event log")
        events = []
        for rec in records:
            try:
                ev, why = logon_event(rec, ident, tuple(cfg.logon_types), dedup)
            except Exception as e:
                log.error("logon record skipped: %s", e); metrics.inc("logon.errors"); continue
            if ev:
                events.append(ev)
                log.info(f"Logon event captured: {ev.activity} for {ev.user} on {ev.host}")
            else:
                if why:
                    d = rec.get('data', {})
                    logon_type = d.get('LogonType', 'unknown')
                    target = d.get('TargetUserName', '')
                    subject = d.get('SubjectUserName', '')
                    # service/network logons (type 3,4,5) are routine system noise; log at DEBUG only
                    level = logging.DEBUG if why == "non_interactive_logon_type" else logging.WARNING
                    log.log(level,
                        f"Logon record skipped: {why} - EventID {rec.get('event_id')} "
                        f"TargetUser={target!r} SubjectUser={subject!r} LogonType={logon_type}"
                    )
                    metrics.inc(f"logon.skipped.{why}")
        spool.put(events)
        metrics.inc("logon.collected", len(events))
        if events:
            metrics.touch("logon")
        log.info(f"Logon agent processed: {len(events)} events kept, {len(records) - len(events)} skipped")
    
    # Use polling instead of subscription (EvtSubscribe fails on this system)
    poll_interval = 2  # Poll every 2 seconds

    def _newest_record_id() -> int:
        """Return the record_id of the most recent matching event, or 0 if none."""
        try:
            q = win32evtlog.EvtQuery(channel, win32evtlog.EvtQueryChannelPath | win32evtlog.EvtQueryReverseDirection, xpath_for(event_ids))
            handles = win32evtlog.EvtNext(q, 1, 0, 0)
            if handles:
                rec = parse_event_xml(win32evtlog.EvtRender(handles[0], win32evtlog.EvtRenderEventXml))
                return rec["record_id"]
        except Exception:
            pass
        return 0

    # Initialise the cursor to "now" so we only pick up events that arrive after startup.
    # This avoids emitting unpaired Logoffs for sessions that began before the agent started.
    last_record_id = _newest_record_id()
    log.info(f"Logon agent starting from record_id={last_record_id}")

    while not stop.is_set():
        try:
            # Query for new events (reverse order, get newest first)
            query = win32evtlog.EvtQuery(channel, win32evtlog.EvtQueryChannelPath | win32evtlog.EvtQueryReverseDirection, xpath_for(event_ids))

            # Collect only records newer than last_record_id.
            new_records = []
            try:
                handles = win32evtlog.EvtNext(query, 100, 0, 0)
                for h in handles:
                    try:
                        rec = parse_event_xml(win32evtlog.EvtRender(h, win32evtlog.EvtRenderEventXml))
                        if rec["record_id"] > last_record_id:
                            new_records.append(rec)
                    except Exception as e:
                        log.error("cannot parse event: %s", e)
            except Exception:
                pass

            # Advance the cursor to the highest record_id we have now seen.
            if new_records:
                last_record_id = max(r["record_id"] for r in new_records)
                # Deliver in chronological order (oldest first)
                new_records.reverse()
                handle(new_records)

            # Poll every N seconds
            time.sleep(poll_interval)

        except Exception as e:
            log.error(f"Logon agent polling error: {e}")
            metrics.inc("logon.errors")
            time.sleep(5)
