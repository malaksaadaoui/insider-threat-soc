"""HTTP agent: monitors web activity from browser history (Chrome/Edge).

Reads browser SQLite databases to capture:
- WWW Visit: web pages visited
- WWW Download: files downloaded via browser

Runs incrementally (saves state to avoid re-reading history).
Polling interval: 60 seconds (browsers write history in batches).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from data_agent.common.config import Config
from data_agent.common.envelope import Event, make_event_id
from data_agent.common.identity import Identity
from data_agent.common.metrics import Metrics
from data_agent.common.spool import Spool

log = logging.getLogger("http")


def history_owner() -> str:
    """Windows account that owns the browser history being read.

    find_history_databases() only looks under %LOCALAPPDATA% of the account running this agent,
    so every visit/download it reads was made by that account (the PC name is NOT a user)."""
    try:
        import getpass
        return getpass.getuser()
    except Exception:
        return ""

# WebKit epoch (Chrome/Edge timestamp format)
WEBKIT_EPOCH = datetime(1601, 1, 1)

# Browser locations (browser name, path relative to %LOCALAPPDATA%)
BROWSER_ROOTS = [
    ("chrome", Path("Google/Chrome/User Data")),
    ("edge", Path("Microsoft/Edge/User Data")),
]

# State file to track last read position
STATE_FILE = Path("data/http_agent_state.json")


def webkit_to_utc(webkit_us: int) -> datetime:
    """Convert WebKit microseconds (since 1601-01-01) to UTC datetime with timezone."""
    dt = WEBKIT_EPOCH + timedelta(microseconds=int(webkit_us))
    # Make timezone-aware (UTC)
    return dt.replace(tzinfo=timezone.utc)


def extract_domain(url: str) -> str:
    """Extract domain from URL. Returns '' if parsing fails."""
    if not url:
        return ""
    try:
        # Simple domain extraction: protocol://domain/path
        if "://" in url:
            domain = url.split("://", 1)[1].split("/", 1)[0]
            # Strip www. prefix
            if domain.startswith("www."):
                domain = domain[4:]
            return domain.lower()
    except Exception:
        pass
    return ""


def find_history_databases() -> list[tuple[str, str, Path]]:
    """Find all Chrome/Edge History database files.
    Returns: list of (browser_name, profile_name, history_db_path)
    """
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        return []
    
    results = []
    for browser_name, rel_path in BROWSER_ROOTS:
        root = Path(base) / rel_path
        if not root.exists():
            continue
        
        # Look for profiles (Default, Profile 1, Profile 2, etc.)
        for profile_dir in sorted(root.iterdir()):
            if not profile_dir.is_dir():
                continue
            
            profile_name = profile_dir.name
            if profile_name not in ("Default",) and not profile_name.startswith("Profile"):
                continue
            
            history_file = profile_dir / "History"
            if history_file.exists():
                results.append((browser_name, profile_name, history_file))
    
    return results


def load_state() -> dict:
    """Load state from JSON file (tracks last read position per browser/profile)."""
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def save_state(state: dict) -> None:
    """Save state to JSON file."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _now_webkit_us() -> int:
    """Current time as WebKit microseconds."""
    return int((datetime.now(timezone.utc) - WEBKIT_EPOCH.replace(tzinfo=timezone.utc)).total_seconds() * 1_000_000)


def _snapshot(db_path: Path, temp_db: Path) -> str:
    """Copy a (possibly browser-locked) History DB to temp_db using a raw file copy.

    NOTE: sqlite3's Connection.backup() must NOT be used here. While Chrome holds
    its lock, backup() retries forever and never raises, which silently freezes
    the whole HTTP thread (no events, no warnings). A plain file copy never
    blocks, and Windows allows reading the file while the browser is running.
    The -wal/-shm side files are copied too so recent visits are included.
    """
    shutil.copy2(db_path, temp_db)
    for suffix in ("-wal", "-shm"):
        side = Path(str(db_path) + suffix)
        if side.exists():
            try:
                shutil.copy2(side, Path(str(temp_db) + suffix))
            except OSError:
                pass
    return "filecopy"


def read_browser_history(db_path: Path, st: dict):
    """Read new visits/downloads using BOTH an id and a timestamp watermark.

    st = {"visit": id, "download": id, "visit_ts": webkit_us, "download_ts": webkit_us}

    Why both: browser row ids can go DOWN (history cleared, profile reset, DB
    restored). With an id-only watermark the agent then stays silent forever.
    A row is new if its id > saved id OR its time > saved time.

    Returns (visits, downloads, new_state, info)
    """
    last_visit = int(st.get("visit", 0))
    last_dl = int(st.get("download", 0))
    now_us = _now_webkit_us()
    # Missing timestamp watermark (old state file) -> start from "now" so we don't flood.
    start_ts = int(st.get("start_ts") or now_us)      # hard floor: nothing older than agent start
    last_visit_ts = int(st.get("visit_ts") or now_us)
    last_dl_ts = int(st.get("download_ts") or now_us)

    temp_dir = Path(tempfile.mkdtemp())
    temp_db = temp_dir / "History_copy"
    info = {"method": "", "db_max_visit": 0, "db_max_ts": 0, "id_reset": False}
    try:
        info["method"] = _snapshot(db_path, temp_db)
        con = sqlite3.connect(str(temp_db))
        try:
            max_visit, max_ts = con.execute(
                "SELECT COALESCE(MAX(id),0), COALESCE(MAX(visit_time),0) FROM visits"
            ).fetchone()
            info["db_max_visit"], info["db_max_ts"] = max_visit, max_ts

            if last_visit > max_visit:           # ids went backwards -> self-heal
                info["id_reset"] = True
                last_visit = max_visit   # ignore id clause; timestamp decides what is new

            visits = con.execute(
                """
                SELECT v.id, v.visit_time, u.url
                FROM visits v JOIN urls u ON v.url = u.id
                WHERE (v.id > ? OR v.visit_time > ?) AND v.visit_time >= ?
                ORDER BY v.id
                """,
                (last_visit, last_visit_ts, start_ts),
            ).fetchall()

            downloads = []
            max_dl = 0
            try:
                max_dl = con.execute("SELECT COALESCE(MAX(id),0) FROM downloads").fetchone()[0]
                if last_dl > max_dl:
                    info["id_reset"] = True
                    last_dl = max_dl
                downloads = con.execute(
                    """
                    SELECT d.id, d.start_time,
                           COALESCE((SELECT url FROM downloads_url_chains
                                     WHERE download_id = d.id
                                     ORDER BY chain_index DESC LIMIT 1), '') AS url
                    FROM downloads d
                    WHERE (d.id > ? OR d.start_time > ?) AND d.start_time >= ?
                    ORDER BY d.id
                    """,
                    (last_dl, last_dl_ts, start_ts),
                ).fetchall()
            except sqlite3.OperationalError:
                pass  # no downloads table
        finally:
            con.close()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    new_state = {
        "visit": max([last_visit] + [r[0] for r in visits]),
        "download": max([last_dl] + [r[0] for r in downloads]),
        "start_ts": start_ts,
        "visit_ts": max([last_visit_ts] + [r[1] for r in visits if r[1]]),
        "download_ts": max([last_dl_ts] + [r[1] for r in downloads if r[1]]),
    }
    return visits, downloads, new_state, info


def run(cfg: Config, spool: Spool, metrics: Metrics, stop: threading.Event) -> None:
    """Main HTTP agent loop."""
    log.info("HTTP agent starting - monitoring browser history")
    
    # Check if browsers exist
    databases = find_history_databases()
    if not databases:
        log.warning("No browser History databases found (Chrome/Edge)")
        log.warning("HTTP agent will not collect any events")
        return
    
    log.info(f"Found {len(databases)} browser profile(s) to monitor:")
    for browser, profile, path in databases:
        log.info(f"  {browser}/{profile}: {path}")
    
    identity = Identity(cfg.user_map_path)
    owner = history_owner()
    log.info(f"Browser history owner (user id): {identity.user_id(owner)}")
    poll_interval = 60  # Check every 60 seconds
    
    
    log.info("Establishing fresh HTTP baseline at startup (history from before now is ignored)")

    start_ts = _now_webkit_us()
    state = {}   # deliberately NOT loading the old state: only activity after startup is collected

    for browser, profile, db_path in databases:
        state_key = f"{browser}/{profile}"
        max_visit = max_download = 0
        temp_dir = Path(tempfile.mkdtemp())
        temp_db = temp_dir / "History_copy"
        try:
            _snapshot(db_path, temp_db)
            con = sqlite3.connect(str(temp_db))
            try:
                max_visit = con.execute("SELECT COALESCE(MAX(id), 0) FROM visits").fetchone()[0]
                try:
                    max_download = con.execute("SELECT COALESCE(MAX(id), 0) FROM downloads").fetchone()[0]
                except sqlite3.OperationalError:
                    max_download = 0
            finally:
                con.close()
            log.info(f"{state_key}: startup baseline visit={max_visit}, download={max_download}")
        except Exception as e:
            # If we cannot read it now, the timestamp filter (start_ts) still prevents old rows.
            log.warning(f"{state_key}: could not read baseline ({e}); relying on start timestamp only")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        state[state_key] = {
            "visit": max_visit, "download": max_download,
            "visit_ts": start_ts, "download_ts": start_ts,
            "start_ts": start_ts,
        }

    save_state(state)

    log.info(
        "HTTP startup baseline established. "
        "Only visits/downloads made after this agent started will be collected."
    )
    log.info(f"HTTP agent will poll every {poll_interval} seconds")

    while not stop.is_set():
        try:
            all_events = []
            pending = {}          # state updates applied only after spool.put succeeds
            ok_profiles = 0
            failed_profiles = 0
            poll_start = time.time()
            
            for browser, profile, db_path in databases:
                state_key = f"{browser}/{profile}"
                st = state.get(state_key, {"visit": 0, "download": 0})
                
                try:
                    visits, downloads, new_st, info = read_browser_history(db_path, st)
                    ok_profiles += 1
                    if info["id_reset"]:
                        log.warning(
                            f"{state_key}: saved id ({st.get('visit')}) > DB max id "
                            f"({info['db_max_visit']}) - history was cleared/reset; "
                            f"switching to timestamp watermark"
                        )
                    if visits or downloads:
                        log.info(f"{state_key}: {len(visits)} new visits, {len(downloads)} new downloads (read via {info['method']})")
                        
                except (OSError, sqlite3.Error) as e:
                    failed_profiles += 1
                    log.warning(f"Could not read {browser}/{profile}: {e}")
                    continue
                
                # Process visits
                for visit_id, timestamp_us, url in visits:
                    if not url or not timestamp_us:
                        continue
                    
                    ts_utc = webkit_to_utc(timestamp_us)
                    domain = extract_domain(url)
                    user = identity.user_id(owner)  # owner of the browser profile, not the PC name
                    
                    # Create event
                    ev = Event(
                        event_id=make_event_id(browser, profile, cfg.host, visit_id, ts_utc.isoformat()),
                        modality="http",
                        host=cfg.host,
                        user=user,
                        ts_utc=ts_utc,
                        activity="WWW Visit",
                        source=f"{browser}_history",
                        payload={
                            "url": url,
                            "domain": domain,
                            "browser": browser,
                            "profile": profile,
                            "visit_id": visit_id,
                        }
                    )
                    all_events.append(ev)
                    
                    # Log each visit like file agent logs each file open
                    log.info(f"WWW Visit: {domain or url[:80]} (by {browser})")
                
                # Process downloads
                for download_id, timestamp_us, url in downloads:
                    if not url or not timestamp_us:
                        continue
                    
                    ts_utc = webkit_to_utc(timestamp_us)
                    domain = extract_domain(url)
                    user = identity.user_id(owner)
                    
                    ev = Event(
                        event_id=make_event_id(browser, profile, cfg.host, download_id, ts_utc.isoformat()),
                        modality="http",
                        host=cfg.host,
                        user=user,
                        ts_utc=ts_utc,
                        activity="WWW Download",
                        source=f"{browser}_history",
                        payload={
                            "url": url,
                            "domain": domain,
                            "browser": browser,
                            "profile": profile,
                            "download_id": download_id,
                        }
                    )
                    all_events.append(ev)
                    
                    # Log each download
                    log.info(f"WWW Download: {domain or url[:80]} (by {browser})")
                
                pending[state_key] = new_st
            
            # Spool all events
            if all_events:
                spool.put(all_events)
                metrics.inc("http.collected", len(all_events))
                metrics.touch("http")
                # Summary log
                log.info(f"HTTP: Captured {len(all_events)} events ({sum(1 for e in all_events if e.activity == 'WWW Visit')} visits, {sum(1 for e in all_events if e.activity == 'WWW Download')} downloads)")
            
            # Advance watermarks only now that events are safely spooled
            state.update(pending)
            save_state(state)
            
            # Debug: poll stats (only shown if log level = DEBUG)
            log.debug(f"HTTP poll completed: profiles ok={ok_profiles} failed={failed_profiles} new_events={len(all_events)}")
            
            # Wait before next poll
            stop.wait(poll_interval)
            
        except Exception as e:
            log.error(f"HTTP agent error: {e}", exc_info=True)
            metrics.inc("http.errors")
            time.sleep(5)