"""Windows Event Log reader (pywin32, WINDOWS ONLY): push-style subscription in pull mode, resumable with a persisted bookmark.

  python -m data_agent.common.winlog --dump 5 --ids 4624,4634,4647     # print the last 5 matching events as parsed records: first check on a new VM
"""
from __future__ import annotations

import argparse
import logging
import os
import threading
from pathlib import Path
from typing import Callable

from data_agent.common.parsers import parse_event_xml

log = logging.getLogger("winlog")
ERROR_NO_MORE_ITEMS = 259


def xpath_for(ids) -> str:
    return "*[System[(" + " or ".join(f"EventID={i}" for i in ids) + ")]]"


class LogTail:
    def __init__(self, channel: str, query: str, bookmark_path: str | Path, start_from: str = "now", on_error: Callable[[str], None] | None = None):
        self.channel, self.query, self.bm_path, self.start_from = channel, query, Path(bookmark_path), start_from
        self.on_error = on_error or (lambda key: None)

    def _save_bookmark(self, ev_handle, bm, ev):
        import win32evtlog
        win32evtlog.EvtUpdateBookmark(bm, ev)
        xml = win32evtlog.EvtRender(bm, win32evtlog.EvtRenderBookmark)
        self.bm_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.bm_path.with_suffix(".tmp")
        tmp.write_text(xml, encoding="utf-8")
        os.replace(tmp, self.bm_path)

    def _subscribe(self, sig):
        import win32evtlog
        bm_xml = self.bm_path.read_text(encoding="utf-8") if self.bm_path.exists() else None
        try:
            if bm_xml:
                bm = win32evtlog.EvtCreateBookmark(bm_xml)
                return win32evtlog.EvtSubscribe(self.channel, win32evtlog.EvtSubscribeStartAfterBookmark, SignalEvent=sig, Query=self.query, Bookmark=bm)
        except Exception as e:          # log cleared / bookmark no longer valid: continue from now and say so, never fail silently
            log.error("bookmark %s unusable (%s): restarting from now; events in between are LOST", self.bm_path, e)
            self.on_error("bookmark_reset")
            self.bm_path.unlink(missing_ok=True)
        flag = win32evtlog.EvtSubscribeStartAtOldestRecord if self.start_from == "oldest" else win32evtlog.EvtSubscribeToFutureEvents
        return win32evtlog.EvtSubscribe(self.channel, flag, SignalEvent=sig, Query=self.query)

    def run(self, handle_batch: Callable[[list[dict]], None], stop: threading.Event) -> None:
        """handle_batch(records) must store the records durably (spool.put) before returning: only then the bookmark moves on."""
        import pywintypes, win32event, win32evtlog
        sig = win32event.CreateEvent(None, 0, 0, None)
        sub = self._subscribe(sig)
        bm = win32evtlog.EvtCreateBookmark(None)
        while not stop.is_set():
            win32event.WaitForSingleObject(sig, 2000)
            while not stop.is_set():
                try:
                    handles = win32evtlog.EvtNext(sub, 100, 0, 0)
                except pywintypes.error as e:
                    if e.winerror == ERROR_NO_MORE_ITEMS:
                        break
                    raise
                if not handles:
                    break
                recs = []
                for h in handles:
                    try:
                        recs.append(parse_event_xml(win32evtlog.EvtRender(h, win32evtlog.EvtRenderEventXml)))
                    except Exception as e:
                        log.error("cannot parse an event: %s", e); self.on_error("parse_error")
                handle_batch(recs)
                self._save_bookmark(None, bm, handles[-1])


def dump_recent(channel: str, ids, n: int) -> list[dict]:
    import pywintypes, win32evtlog
    q = win32evtlog.EvtQuery(channel, win32evtlog.EvtQueryChannelPath | win32evtlog.EvtQueryReverseDirection, xpath_for(ids))
    out = []
    while len(out) < n:
        try:
            hs = win32evtlog.EvtNext(q, n - len(out), 0, 0)
        except pywintypes.error as e:
            if e.winerror == ERROR_NO_MORE_ITEMS:
                break
            raise
        if not hs:
            break
        out += [parse_event_xml(win32evtlog.EvtRender(h, win32evtlog.EvtRenderEventXml)) for h in hs]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="Security"); ap.add_argument("--ids", default="4624,4634,4647"); ap.add_argument("--dump", type=int, default=5)
    a = ap.parse_args()
    for rec in dump_recent(a.channel, [int(x) for x in a.ids.split(",")], a.dump):
        print(rec["time"], rec["event_id"], rec["computer"], {k: v for k, v in rec["data"].items() if v not in ("", "-")})
