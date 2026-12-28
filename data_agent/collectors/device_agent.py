"""Device agent: WMI Win32_VolumeChangeEvent (volume arrival = Connect, removal = Disconnect) for REMOVABLE volumes only -> Event(modality='device').
WINDOWS ONLY (wmi + pywin32). The event has no user: the active interactive session's user is attached (agent/winsession.py)."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone

from data_agent.common.config import Config
from data_agent.common.envelope import Event, make_event_id
from data_agent.common.identity import Identity
from data_agent.common.metrics import Metrics
from data_agent.common.spool import Spool

log = logging.getLogger("device")
EVENT_ARRIVAL, EVENT_REMOVAL = 2, 3
_FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)

# file_tree snapshot taken at Connect (CERT device.csv convention: a Connect row lists the device's content, a Disconnect
# row lists nothing). CERT's file_tree holds the drive root and its folders (mean ~4 paths on a Connect row), so folders
# are listed, not every file: the model reads the COUNT of paths (ft_n_paths) and was trained on that scale.
TREE_MAX_PATHS = 500          # cap on listed paths (a huge drive must not produce an out-of-scale count or a slow scan)
TREE_MAX_SECONDS = 5.0        # time budget for the scan, so the polling loop is never blocked for long
TREE_SKIP = {"system volume information", "$recycle.bin", "recycler", "found.000"}


def snapshot_file_tree(drive: str, max_paths: int = TREE_MAX_PATHS, max_seconds: float = TREE_MAX_SECONDS) -> dict:
    """-> {"file_tree": ["E:\\", "E:\\Backup", "E:\\Backup\\Nova", ...], "file_tree_files": n, "file_tree_truncated": bool}.
    The drive root and every folder on it (breadth first), Windows system folders skipped; files are counted, not listed."""
    import os
    root = drive.rstrip("\\/") + "\\"
    paths, n_files, truncated = [root], 0, False
    queue, t0 = [root], time.monotonic()
    while queue:
        if len(paths) >= max_paths or time.monotonic() - t0 > max_seconds:
            truncated = True
            break
        folder = queue.pop(0)
        try:
            with os.scandir(folder) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name.lower() in TREE_SKIP:
                                continue
                            if len(paths) >= max_paths:
                                truncated = True
                                break
                            paths.append(entry.path.rstrip("\\/"))
                            queue.append(entry.path)
                        else:
                            n_files += 1
                    except OSError:
                        continue
        except OSError as e:
            log.debug("cannot list %s: %s", folder, e)
    return {"file_tree": paths, "file_tree_files": n_files, "file_tree_truncated": truncated}


def filetime_to_utc(value) -> datetime:
    try:
        return _FILETIME_EPOCH + timedelta(microseconds=int(value) / 10)
    except (TypeError, ValueError):
        return datetime.now(timezone.utc)


def describe_volume(ld) -> dict:
    """Facts about a logical disk (drive letter). A USB hard disk reports DriveType 3 (fixed), so the physical disk's interface is checked too."""
    info = {"drive": ld.DeviceID, "drive_type": int(ld.DriveType or 0), "volume_name": ld.VolumeName, "volume_serial": ld.VolumeSerialNumber,
            "size_bytes": int(ld.Size) if ld.Size else None, "model": None, "interface": None, "pnp_id": None, "serial": None}
    try:
        for part in ld.associators(wmi_association_class="Win32_LogicalDiskToPartition"):
            for disk in part.associators(wmi_association_class="Win32_DiskDriveToDiskPartition"):
                info.update(model=disk.Model, interface=disk.InterfaceType, pnp_id=disk.PNPDeviceID, serial=disk.SerialNumber)
    except Exception as e:
        log.warning("cannot resolve the physical disk of %s: %s", ld.DeviceID, e)
    info["removable"] = info["drive_type"] == 2 or info["interface"] == "USB" or (info["pnp_id"] or "").upper().startswith("USBSTOR")
    return info


def run(cfg: Config, spool: Spool, metrics: Metrics, stop: threading.Event) -> None:
    import wmi
    from data_agent.common.winsession import active_user
    
    c, ident, known = wmi.WMI(), Identity(cfg.user_map_path), {}
    
    # Scan initial state
    for ld in c.Win32_LogicalDisk():
        d = describe_volume(ld)
        if d["removable"]:
            known[d["drive"]] = {**d, "preexisting": True}
    
    log.info("watching volume changes; removable now: %s", sorted(known))
    
    # Polling approach: scan drives every 2 seconds instead of using unreliable WMI event subscription
    while not stop.is_set():
        try:
            # Get current removable drives
            current_drives = {}
            for ld in c.Win32_LogicalDisk():
                d = describe_volume(ld)
                if d["removable"]:
                    current_drives[d["drive"]] = d
            
            ts = datetime.now(timezone.utc)
            
            # Check for new drives (Connect events)
            for drive, desc in current_drives.items():
                if drive not in known:
                    who = active_user()
                    host = cfg.host
                    tree = snapshot_file_tree(drive)          # what is on the device when it is plugged in
                    e = Event(
                        event_id=make_event_id("wmi", host, drive, EVENT_ARRIVAL, ts.isoformat(), desc.get("volume_serial")),
                        modality="device",
                        host=host,
                        user=ident.user_id(who[0] if who else None),
                        ts_utc=ts,
                        activity="Connect",
                        source="wmi:Win32_LogicalDisk",
                        payload={**desc, **tree, "domain": who[1] if who else None}
                    )
                    spool.put([e])
                    metrics.inc("device.collected")
                    metrics.touch("device")
                    log.info("USB Connect: %s (%d folders listed, %d files%s)", drive, len(tree["file_tree"]),
                             tree["file_tree_files"], ", truncated" if tree["file_tree_truncated"] else "")
                    known[drive] = desc
            
            # Check for removed drives (Disconnect events)
            removed_drives = set(known.keys()) - set(current_drives.keys())
            for drive in removed_drives:
                desc = known.pop(drive)
                if not desc.get("preexisting"):  # Only report if it wasn't there at startup
                    who = active_user()
                    host = cfg.host
                    e = Event(
                        event_id=make_event_id("wmi", host, drive, EVENT_REMOVAL, ts.isoformat(), desc.get("volume_serial")),
                        modality="device",
                        host=host,
                        user=ident.user_id(who[0] if who else None),
                        ts_utc=ts,
                        activity="Disconnect",
                        source="wmi:Win32_LogicalDisk",
                        # CERT convention: a Disconnect row lists nothing (ft_n_paths = 0)
                        payload={**desc, "file_tree": [], "domain": who[1] if who else None}
                    )
                    spool.put([e])
                    metrics.inc("device.collected")
                    metrics.touch("device")
                    log.info("USB Disconnect: %s", drive)
            
            time.sleep(2)
        
        except Exception as e:
            log.exception("device polling error: %s", e)
            metrics.inc("device.errors")
            time.sleep(2)
