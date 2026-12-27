"""File agent using Watchdog for real-time file system monitoring.

Monitors selected employee folders on C: and removable USB drives.
Includes sensitivity classification and enhanced file metadata.
Can optionally supplement with Windows Event Log for file open (read) tracking.

Changes vs previous version
- Raw watchdog callbacks go through EventRefiner (event_refiner.py): one logical event per
  user action (create/write/open/copy/move/delete) instead of create+write / delete+create+write.
- File Copy and File Move are new activities (see ACTION_LABEL). If envelope.Event or your
  CSV export validates activity names, add them there.
- from_removable is now set for copies FROM a USB drive (src_path on removable).
- Sensitivity is computed from the path even for deleted files (was 0/"unknown" for deletes).
- Sensitive keywords match whole words ("hr" no longer matches "three"/"chrome").
- USB watches are unscheduled on removal, so re-inserting a stick is watched again.
- Event Log opens: baseline record id at startup (no replay of old 4663 history) and
  noisy system processes are skipped.
"""
from __future__ import annotations

import ctypes
import logging
import os
import re
import string
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Set

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from data_agent.common.config import Config
from data_agent.common.envelope import Event, make_event_id
from data_agent.common.event_refiner import EventRefiner
from data_agent.common.identity import Identity
from data_agent.common.metrics import Metrics
from data_agent.common.parsers import Collapser
from data_agent.common.spool import Spool

log = logging.getLogger("file")

ACTION_LABEL = {
    "file_create": "File Create",
    "file_write":  "File Write",
    "file_open":   "File Open",
    "file_copy":   "File Copy",
    "file_move":   "File Move",
    "file_delete": "File Delete",
}

# ==================== Sensitivity Classification ====================

HIGH_SENS_EXT = {".pem", ".key", ".pfx", ".p12", ".env", ".sql", ".bak", ".db", ".sqlite", ".mdb", ".accdb"}
MED_SENS_EXT  = {".xlsx", ".docx", ".pdf", ".csv", ".pptx", ".json", ".xml", ".txt", ".zip", ".7z", ".rar"}
SENS_KEYWORDS = ["financial", "hr", "confidential", "secret", "private", "credentials", "password", "sensitive", "payroll"]

# whole-word match: "hr" matches ...\HR\... or hr_docs but not "three" or "chrome"
_SENS_RE = re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, SENS_KEYWORDS)) + r")(?![a-z0-9])")

# Processes whose reads are noise for "File Open" (indexers, antivirus, services)
OPEN_IGNORE_PROCESSES = {
    "searchindexer.exe", "searchprotocolhost.exe", "searchfilterhost.exe",
    "msmpeng.exe", "nissrv.exe", "svchost.exe", "system", "backgroundtaskhost.exe",
    "explorer.exe",  # Windows Explorer auto-opening for thumbnails/previews
}

TEMP_EXT   = {".tmp", ".temp", ".crdownload", ".part", ".partial"}
TEMP_NAMES = {"thumbs.db", "desktop.ini"}


def infer_sensitivity(file_path: str) -> tuple[int, str]:
    """Classify file sensitivity. Returns (level, reason). 0=low, 1=medium, 2=high."""
    ext = Path(file_path).suffix.lower()
    path_lower = file_path.lower()
    if ext in HIGH_SENS_EXT:
        return 2, f"high_ext_{ext}"
    m = _SENS_RE.search(path_lower)
    if m:
        return 2, f"sensitive_keyword_{m.group(1)}"
    if ext in MED_SENS_EXT:
        return 1, f"medium_ext_{ext}"
    return 0, "normal_file"


def get_file_size_category(size_bytes: int) -> str:
    if size_bytes < 1024:               return "tiny"
    if size_bytes < 1024 * 1024:        return "small"
    if size_bytes < 10 * 1024 * 1024:   return "medium"
    if size_bytes < 100 * 1024 * 1024:  return "large"
    return "huge"


def get_removable_drives() -> Set[str]:
    """Return set of removable drive letters like {'E:', 'F:'}."""
    if os.name != "nt":
        return set()
    DRIVE_REMOVABLE = 2
    drives = set()
    for letter in string.ascii_uppercase:
        drive = f"{letter}:"
        try:
            if ctypes.windll.kernel32.GetDriveTypeW(drive) == DRIVE_REMOVABLE and os.path.exists(drive):
                drives.add(drive)
        except Exception as e:
            log.debug(f"Cannot check drive {drive}: {e}")
    return drives


def get_current_user() -> str:
    try:
        import getpass
        return getpass.getuser()
    except Exception:
        return "SYSTEM"


# The agent's own install folder (exports, reports, spool, state files). When a watched folder such as the Desktop
# contains it, its own writes would otherwise be recorded as employee file activity (a feedback loop).
AGENT_ROOT = os.path.normcase(str(Path(__file__).resolve().parents[2])) + os.sep   # project root


def is_agent_own_path(path: str) -> bool:
    return os.path.normcase(os.path.abspath(path)).startswith(AGENT_ROOT)


def should_monitor_path(path: str, monitored_paths: list, removable_drives: Set[str]) -> bool:
    if is_agent_own_path(path):
        return False
    path_upper = path.upper()
    for drive in removable_drives:
        if path_upper.startswith(drive.upper()):
            return True
    for monitored in monitored_paths:
        if path_upper.startswith(monitored.upper()):
            return True
    return False


def _newest_record_id(win32evtlog, parse_event_xml, xpath: str) -> int:
    """Record id of the newest matching Security event — prevents replaying history at startup."""
    try:
        q = win32evtlog.EvtQuery(
            "Security",
            win32evtlog.EvtQueryChannelPath | win32evtlog.EvtQueryReverseDirection,
            xpath,
        )
        hs = win32evtlog.EvtNext(q, 1, 0, 0)
        if hs:
            rec = parse_event_xml(win32evtlog.EvtRender(hs[0], win32evtlog.EvtRenderEventXml))
            return int(rec["record_id"])
    except Exception as e:
        log.debug(f"Cannot read baseline record id: {e}")
    return 0


def track_file_opens_from_eventlog(
    cfg: Config, spool: Spool, metrics: Metrics, stop: threading.Event,
    identity: Identity, collapser: Collapser,
    monitored_paths: list, removable_drives: Set[str],
) -> None:
    """Track file opens (read access) from Windows Security Event Log 4663.

    Requires: Audit File System enabled AND a Read-data SACL on the watched folders.
    Without those, no 4663 events are produced and no opens are ever seen.
    Run scripts/setup_audit.ps1 as Administrator to configure both.
    """
    try:
        import win32evtlog
        from data_agent.common.winlog import xpath_for
        from data_agent.common.parsers import parse_event_xml, file_event, PathResolver
        from .file_agent import dos_device_map
    except ImportError as e:
        log.warning(f"File open tracking requires pywin32: {e}")
        return

    try:
        log.info("Starting file open tracking from Security Event 4663")
        resolver = PathResolver(dos_device_map)
        xpath = xpath_for([4663])
        last_record_id = _newest_record_id(win32evtlog, parse_event_xml, xpath)

        # Check whether 4663 events exist at all — warn early if audit is not configured.
        if last_record_id == 0:
            log.warning(
                "No Security Event 4663 records found. File opens will NOT be captured. "
                "Run scripts/setup_audit.ps1 as Administrator to enable File System auditing, "
                "then restart the agent."
            )
        else:
            log.info("Security Event 4663 is available (record_id=%d). File opens will be captured.", last_record_id)

        poll_interval = 1  # Poll every 1 second for faster detection
        start_ts = time.time() - 1.0   # only opens that happen after the agent started
        own_pid = os.getpid()          # ignore the agent's own directory scans / rescans
        
        poll_count = 0
        last_status_log = time.time()
        last_activity_log = time.time()

        while not stop.is_set():
            try:
                # Log status every 30 seconds only if there's activity
                poll_count += 1
                now = time.time()
                if now - last_status_log > 300:  # Every 5 minutes instead of 30 seconds
                    log.debug(f"File open tracking: Polled {poll_count} times, last_record_id={last_record_id}")
                    last_status_log = now
                    poll_count = 0
                
                query = win32evtlog.EvtQuery(
                    "Security",
                    win32evtlog.EvtQueryChannelPath | win32evtlog.EvtQueryReverseDirection,
                    xpath,
                )
                new_records = []
                try:
                    handles = win32evtlog.EvtNext(query, 500, 0, 0)
                    for h in handles:
                        try:
                            rec = parse_event_xml(win32evtlog.EvtRender(h, win32evtlog.EvtRenderEventXml))
                            if rec["record_id"] > last_record_id:
                                try:
                                    if rec["time"].timestamp() < start_ts:
                                        last_record_id = max(last_record_id, rec["record_id"])
                                        continue   # history from before startup
                                except Exception:
                                    pass
                                new_records.append(rec)
                        except Exception as e:
                            log.debug(f"Cannot parse event: {e}")
                except Exception:
                    pass

                if new_records:
                    last_record_id = max(r["record_id"] for r in new_records)
                    new_records.reverse()
                    events = []
                    skipped_reasons = {}
                    for rec in new_records:
                        try:
                            d = rec["data"]
                            # Let file_event's access_activity function determine if this is a File Open
                            # It will properly handle composite masks and prioritize DELETE > WRITE > READ
                            proc = os.path.basename(d.get("ProcessName", "")).lower()
                            if proc in OPEN_IGNORE_PROCESSES:
                                skipped_reasons["ignored_process"] = skipped_reasons.get("ignored_process", 0) + 1
                                continue
                            try:
                                if int(str(d.get("ProcessId", "0")), 0) == own_pid:
                                    skipped_reasons["own_process"] = skipped_reasons.get("own_process", 0) + 1
                                    continue   # our own scans
                            except ValueError:
                                pass
                            path_raw = d.get("ObjectName", "")
                            path, drive = resolver.to_dos(path_raw)
                            
                            # Filter system noise files
                            path_lower = path.lower()
                            if any(x in path_lower for x in ["desktop.ini", "thumbs.db", "~$"]):
                                skipped_reasons["system_file"] = skipped_reasons.get("system_file", 0) + 1
                                continue
                            
                            if os.path.isdir(path):
                                skipped_reasons["is_directory"] = skipped_reasons.get("is_directory", 0) + 1
                                continue       # folder listing, not a file open
                            if not should_monitor_path(path, monitored_paths, removable_drives):
                                skipped_reasons["not_monitored_path"] = skipped_reasons.get("not_monitored_path", 0) + 1
                                log.debug(f"Path not monitored: {path}")
                                continue
                            
                            # Check if this is a read operation (file open)
                            # For file open tracking, we want ANY read access, even if write intent is also present
                            # Actual writes are handled by watchdog, so we focus on the "opening" action here
                            mask = int(d.get("AccessMask", "0"), 16)
                            READ_DATA = 0x1
                            WRITE_DATA = 0x2
                            APPEND_DATA = 0x4
                            
                            has_read = bool(mask & READ_DATA)
                            has_write_only = bool(mask & (WRITE_DATA | APPEND_DATA)) and not has_read
                            
                            # Skip pure writes (no read) - watchdog handles those
                            # But capture any read access (pure read OR read+write intent)
                            if has_write_only:
                                skipped_reasons["write_only"] = skipped_reasons.get("write_only", 0) + 1
                                log.debug(f"Write-only access (not a file open): {path}")
                                continue
                                
                            if not has_read:
                                # Neither read nor write data access (probably just metadata/attributes)
                                skipped_reasons["no_data_access"] = skipped_reasons.get("no_data_access", 0) + 1
                                continue
                            
                            # This is a file open (has read access) - create event
                            # Don't use collapser for Event Log opens - they're already sparse
                            # and we don't want to miss legitimate opens
                            ev, why = file_event(rec, identity, resolver, None)  # Pass None for collapser
                            if ev:
                                # Override activity to "File Open" since this is from open tracking
                                # (file_event might classify as "File Write" if write flags are present)
                                ev.activity = "File Open"
                                events.append(ev)
                                log.info(f"File open: {path} (by {proc or '?'})")
                            else:
                                skipped_reasons[f"rejected_{why}"] = skipped_reasons.get(f"rejected_{why}", 0) + 1
                                # Only log individual rejections at debug level
                                log.debug(f"File open rejected: {path} (by {proc or '?'}) - {why}")
                                log.debug(f"Event rejected ({why}): {path}")
                        except Exception as e:
                            skipped_reasons["exception"] = skipped_reasons.get("exception", 0) + 1
                            log.debug(f"File open record skipped: {e}")
                    if skipped_reasons:
                        # Only log if there are interesting skips (not just own_process or noise_account)
                        interesting_skips = {k: v for k, v in skipped_reasons.items() 
                                            if k not in ['own_process', 'rejected_noise_account']}
                        if interesting_skips:
                            log.debug(f"File open tracking skipped: {interesting_skips}")
                    if events:
                        spool.put(events)
                        metrics.inc("file.collected", len(events))
                        metrics.touch("file")

                time.sleep(poll_interval)

            except Exception as e:
                log.error(f"File open tracking error: {e}")
                time.sleep(5)

    except ImportError:
        log.warning("File open tracking requires pywin32 (not available)")
    except Exception as e:
        log.error(f"File open tracking failed: {e}")


class FileEventHandler(FileSystemEventHandler):
    """Watchdog handler. Raw callbacks are fed to EventRefiner, which emits one event per user action."""

    def __init__(
        self,
        host: str,
        identity: Identity,
        spool: Spool,
        metrics: Metrics,
        collapser: Collapser | None,
        monitored_paths: list,
        removable_drives: Set[str],
        touch_opens: bool = True,
    ):
        super().__init__()
        self.host = host
        self.identity = identity
        self.spool = spool
        self.metrics = metrics
        self.collapser = collapser
        self.monitored_paths = monitored_paths
        self.removable_drives = removable_drives
        self.current_user = get_current_user()
        # touch_opens=False when real opens come from Event Log 4663 (avoids double counting)
        self.refiner = EventRefiner(
            emit=self._emit_refined,
            is_removable=self._is_removable,
            touch_opens=touch_opens,
        )
        self.refiner.start()

    # ---------- helpers ----------

    def _is_removable(self, path: str) -> bool:
        pu = path.upper()
        return any(pu.startswith(d.upper()) for d in self.removable_drives)

    def _should_process(self, path: str) -> bool:
        path_lower = path.lower()
        base = os.path.basename(path_lower)
        # Filter temp files and system noise
        if base.startswith("~$") or base in TEMP_NAMES or os.path.splitext(base)[1] in TEMP_EXT:
            return False
        # Filter overly long hex filenames (indexer/cache artifacts, 64+ hex chars)
        name_no_ext = os.path.splitext(base)[0]
        if len(name_no_ext) >= 64 and all(c in "0123456789abcdef" for c in name_no_ext):
            return False
        if any(x in path_lower for x in ["__pycache__", ".pyc", ".jsonl", "spool.db",
                                          "raw_events.db", ".git", ".venv", "node_modules"]):
            return False
        if any(x in path_lower for x in ["$recycle.bin", "system volume information",
                                          "windows\\temp", "appdata\\local\\temp",
                                          "appdata\\local\\microsoft"]):
            return False
        return should_monitor_path(path, self.monitored_paths, self.removable_drives)

    # ---------- event construction ----------

    def _make_event(
        self, path: str, activity: str, event_type: str, src_path: str | None = None
    ) -> Event | None:
        if not self._should_process(path):
            return None

        user = self.current_user
        if self.identity.is_noise(user):
            return None
        user_id = self.identity.user_id(user)

        drive = path[:2].upper() if len(path) >= 2 and path[1] == ":" else ""

        ts = time.time()
        if self.collapser is not None:
            if self.collapser.is_repeat((self.host, user_id, path.lower(), activity), ts):
                return None

        is_removable  = self._is_removable(path)
        src_removable = bool(src_path) and self._is_removable(src_path)

        to_removable   = is_removable and activity in ("File Write", "File Create", "File Copy", "File Move")
        from_removable = src_removable or (is_removable and activity == "File Open")

        file_size, size_category = None, "unknown"
        file_ext = Path(path).suffix.lower()
        # Classify from path itself so deletes still get a sensitivity score.
        sensitivity_level, sensitivity_reason = infer_sensitivity(path)
        try:
            if os.path.isfile(path):
                file_size = os.path.getsize(path)
                size_category = get_file_size_category(file_size)
        except (OSError, PermissionError):
            pass

        ts_utc   = datetime.fromtimestamp(ts, tz=timezone.utc)
        event_id = make_event_id("watchdog", self.host, path, activity, ts_utc.isoformat())

        payload: dict = {
            "path":             path,
            "drive":            drive,
            "to_removable":     to_removable,
            "from_removable":   from_removable,
            "process":          "watchdog",
            "process_path":     "",
            "file_extension":   file_ext,
            "file_size_bytes":  file_size,
            "file_size_category": size_category,
            "sensitivity_level":  sensitivity_level,
            "sensitivity_reason": sensitivity_reason,
            "is_usb":           is_removable or src_removable,
        }
        if src_path:
            payload["src_path"] = src_path

        return Event(
            event_id=event_id,
            modality="file",
            host=self.host,
            user=user_id,
            ts_utc=ts_utc,
            activity=activity,
            source=f"watchdog:{event_type}",
            payload=payload,
        )

    def _emit_refined(self, e: dict) -> None:
        """Callback from EventRefiner: build, spool and log one event."""
        try:
            activity = ACTION_LABEL[e["action"]]
            ev = self._make_event(
                e["path"], activity,
                e.get("evidence") or e["action"],
                src_path=e.get("src_path"),
            )
            if not ev:
                return

            ev.payload["evidence"] = e.get("evidence")
            self.spool.put([ev])
            self.metrics.inc("file.collected", 1)
            self.metrics.touch("file")

            level    = ev.payload.get("sensitivity_level", 0)
            sens     = " [HIGH SENSITIVITY]" if level == 2 else (" [MEDIUM]" if level == 1 else "")
            size_cat = ev.payload.get("file_size_category")
            size_info = f" ({size_cat})" if ev.payload.get("file_size_bytes") else ""
            src      = f" from {e['src_path']}" if e.get("src_path") else ""
            log.info(f"File event: {activity}{sens}{size_info} [{e.get('evidence')}] - {e['path']}{src}")

        except Exception as ex:
            log.error(f"Error emitting file event: {ex}")
            self.metrics.inc("file.errors")

    # ---------- watchdog callbacks ----------

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._should_process(event.src_path):
            self.refiner.feed("created", event.src_path)

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._should_process(event.src_path):
            self.refiner.feed("modified", event.src_path)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._should_process(event.src_path):
            self.refiner.feed("deleted", event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src  = event.src_path
        dest = getattr(event, "dest_path", None)
        if not dest:
            return
        src_ok  = self._should_process(src)
        dest_ok = self._should_process(dest)
        if src_ok and dest_ok:
            self.refiner.feed("moved", src, dest)       # one move event, both paths kept
        elif src_ok:
            self.refiner.feed("deleted", src)           # moved out of monitored area
        elif dest_ok:
            self.refiner.feed("created", dest)          # moved into monitored area

    def close(self) -> None:
        self.refiner.stop()


def run(cfg: Config, spool: Spool, metrics: Metrics, stop: threading.Event) -> None:
    """Main file monitoring loop using Watchdog."""
    log.info("Starting Watchdog-based file monitoring agent")

    monitored_paths = cfg.watched_paths or []
    host        = cfg.host
    track_opens = cfg.track_file_opens

    identity  = Identity(cfg.user_map_path)
    collapser = Collapser(cfg.file_collapse_seconds)

    removable_drives = get_removable_drives()
    log.info(f"Initial removable drives: {removable_drives}")

    event_handler = FileEventHandler(
        host=host,
        identity=identity,
        spool=spool,
        metrics=metrics,
        collapser=collapser,
        monitored_paths=monitored_paths,
        removable_drives=removable_drives,
        touch_opens=not track_opens,
    )

    observer = Observer()
    watches: dict = {}       # normpath -> ObservedWatch (needed to unschedule on USB removal)
    last_summary: list = [None]

    # Prime the baseline for existing files so the refiner can recognise copies.
    # Runs in the background so startup is not blocked by large folders.
    prime_paths = [os.path.normpath(p) for p in monitored_paths if os.path.exists(p)]
    if prime_paths:
        threading.Thread(
            target=event_handler.refiner.prime,
            args=(prime_paths,),
            daemon=True,
            name="file-prime",
        ).start()

    def update_watches() -> None:
        """Sync watched paths with config + currently inserted removable drives."""
        current_removable = get_removable_drives()
        event_handler.removable_drives = current_removable

        paths_to_watch: set[str] = set()
        for path in monitored_paths:
            if os.path.exists(path):
                paths_to_watch.add(os.path.normpath(path))
        for drive in current_removable:
            if os.path.exists(drive):
                paths_to_watch.add(drive + "\\")

        # Unschedule watches that are gone (USB removed) so re-inserting starts a fresh watch.
        for path in list(watches):
            if path not in paths_to_watch:
                try:
                    observer.unschedule(watches.pop(path))
                    log.info(f"Stopped watching (no longer available): {path}")
                except Exception as e:
                    log.error(f"Error removing watch for {path}: {e}")
                    watches.pop(path, None)

        for path in paths_to_watch - set(watches):
            try:
                watches[path] = observer.schedule(event_handler, path, recursive=True)
                log.info(f"Watching: {path}")
                # Prime new USB drives so copies to the stick can be detected.
                if path[:2].upper() in {d.upper() for d in current_removable}:
                    threading.Thread(
                        target=event_handler.refiner.prime,
                        args=([path], 3, 20_000),
                        daemon=True,
                        name="usb-prime",
                    ).start()
            except Exception as e:
                log.error(f"Cannot watch {path}: {e}")

        summary = sorted(paths_to_watch)
        if summary != last_summary[0]:
            last_summary[0] = summary
            if summary:
                log.info(f"Currently watching {len(summary)} path(s): {summary}")
            else:
                log.warning("No paths to watch. Add 'watched_paths' to config.json or insert a USB drive.")

    update_watches()

    try:
        observer.start()
        log.info("Watchdog observer started")
    except Exception as e:
        log.error(f"Failed to start observer: {e}")
        return

    if track_opens:
        log.info("File open tracking enabled - will supplement with Windows Event Log")
        try:
            threading.Thread(
                target=track_file_opens_from_eventlog,
                args=(cfg, spool, metrics, stop, identity, collapser, monitored_paths, removable_drives),
                daemon=True,
            ).start()
        except Exception as e:
            log.error(f"Failed to start file open tracking: {e}")
    else:
        log.info("Event Log open tracking disabled - 'File Open' comes from the metadata-touch heuristic only")

    rescan_interval = 5.0
    last_rescan = time.time()

    try:
        while not stop.is_set():
            now = time.time()
            if now - last_rescan > rescan_interval:
                update_watches()
                last_rescan = now
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("File agent interrupted")
    finally:
        event_handler.close()
        observer.stop()
        observer.join(timeout=5)
        log.info("Watchdog observer stopped")



