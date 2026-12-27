"""EventRefiner: collapses raw Watchdog callbacks into one logical file event per user action.

Raw Watchdog produces noisy sequences for a single user action, e.g.:
  - Save a file  → modified (or created + modified + modified)
  - Copy to USB  → created  + modified
  - Rename       → moved (watchdog native) or deleted + created
  - Open (read)  → no Watchdog event (Watchdog cannot detect pure reads)

This class buffers raw callbacks for a short window, then emits exactly one
logical event per path with an action label.

Action labels emitted:
  file_create   new file, no prior baseline record and not a cross-drive copy
  file_write    existing file size changed
  file_copy     new file on a different drive, same basename + size as a known file
  file_delete   file removed
  file_open     file touched (metadata write, size unchanged) — heuristic only;
                reliable open detection requires Security Event 4663

NOTE: rename and same-drive move are intentionally suppressed. They are not
exfiltration signals and have no equivalent in the model's training vocabulary.
Cross-drive moves are captured as file_copy (data left the original drive).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable

log = logging.getLogger("file")

# How long to wait after the last callback before classifying an entry.
# 1 s is enough to merge create+modify bursts and to let a "moved" event
# cancel an already-pending "deleted" for the same path.
DEBOUNCE_S = 1.0

_COPY_SIZE_TOL = 0  # bytes: dest must match src exactly


class EventRefiner:
    """Thread-safe. Call start() once, feed() from watchdog callbacks, stop() on shutdown."""

    def __init__(
        self,
        emit: Callable[[dict], None],
        is_removable: Callable[[str], bool],
        touch_opens: bool = True,
    ) -> None:
        self._emit = emit
        self._is_removable = is_removable
        self._touch_opens = touch_opens

        # path.lower() -> size in bytes; populated by prime(), updated on every classified event
        self._baseline: dict[str, int] = {}
        self._baseline_lock = threading.Lock()

        # path.lower() -> {"path": str, "ops": set[str], "src": str|None, "last": float}
        self._pending: dict[str, dict] = {}
        self._pending_lock = threading.Lock()

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="file-refiner")

    # ---------------------------------------------------------------- public API

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)

    def prime(self, paths: list[str], max_depth: int = 6, max_files: int = 50_000) -> None:
        """Walk *paths* and snapshot (path → size) so copy detection works at startup."""
        updates: dict[str, int] = {}
        count = 0
        for root in paths:
            for dirpath, _, filenames in os.walk(root):
                if dirpath.replace(root, "").count(os.sep) > max_depth:
                    continue
                for fname in filenames:
                    if count >= max_files:
                        break
                    full = os.path.join(dirpath, fname)
                    try:
                        updates[full.lower()] = os.path.getsize(full)
                        count += 1
                    except OSError:
                        pass
        with self._baseline_lock:
            self._baseline.update(updates)
        log.debug("EventRefiner primed %d files", count)

    def feed(self, op: str, path: str, dest: str | None = None) -> None:
        """Receive one raw Watchdog callback.

        op   : "created" | "modified" | "deleted" | "moved"
        path : always the source path
        dest : destination path, only for "moved"
        """
        key = path.lower()
        now = time.monotonic()

        with self._pending_lock:
            if op == "moved" and dest:
                dest_key = dest.lower()
                src_drive  = path[:2].upper() if len(path) >= 2 and path[1] == ":" else ""
                dest_drive = dest[:2].upper() if len(dest) >= 2 and dest[1] == ":" else ""

                if src_drive and dest_drive and src_drive != dest_drive:
                    # Cross-drive move: treat as a copy to the destination.
                    # The source will also appear as a delete — that's correct.
                    self._merge(key,      "deleted", path, None, now)
                    self._merge(dest_key, "created", dest, path, now)
                else:
                    # Same-drive rename/move: suppress entirely.
                    # Not an exfiltration signal; not in the model vocabulary.
                    self._pending.pop(key, None)       # cancel any pending delete for src
                    self._pending.pop(dest_key, None)  # cancel any pending entry for dest
            else:
                self._merge(key, op, path, None, now)

    # ---------------------------------------------------------------- internals

    def _merge(self, key: str, op: str, path: str, src: str | None, now: float) -> None:
        entry = self._pending.get(key)
        if entry is None:
            self._pending[key] = {"path": path, "ops": {op}, "src": src, "last": now}
        else:
            entry["ops"].add(op)
            entry["last"] = now
            if src and not entry["src"]:
                entry["src"] = src

    def _loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(DEBOUNCE_S / 2)
            self._flush()
        self._flush(force=True)

    def _flush(self, force: bool = False) -> None:
        now = time.monotonic()
        ready = []
        with self._pending_lock:
            for key, entry in list(self._pending.items()):
                if force or (now - entry["last"]) >= DEBOUNCE_S:
                    ready.append((key, entry))
                    del self._pending[key]
        for key, entry in ready:
            event = self._classify(key, entry)
            if event:
                self._emit(event)

    def _classify(self, key: str, entry: dict) -> dict | None:
        ops  = entry["ops"]
        path = entry["path"]
        src  = entry["src"]   # set when this is the destination of a cross-drive move/copy

        # ---- delete (no create in same window) → plain deletion ----
        if "deleted" in ops and "created" not in ops:
            with self._baseline_lock:
                self._baseline.pop(key, None)
            return {"action": "file_delete", "path": path, "evidence": "deleted", "src_path": None}

        # ---- created with a src path → cross-drive copy ----
        # (src is set by feed() for cross-drive moves, or by the copy-origin search below)
        if src and "created" in ops:
            self._update_baseline(key, path)
            return {"action": "file_copy", "path": path, "evidence": "created_cross_drive", "src_path": src}

        # ---- created (no src yet) → new file; check if it's a copy ----
        if "created" in ops:
            new_size = self._file_size(path)
            if new_size is not None and new_size > 0:
                origin = self._find_copy_origin(key, path, new_size)
                if origin:
                    self._update_baseline(key, path)
                    return {"action": "file_copy", "path": path, "evidence": "created_size_match", "src_path": origin}
            self._update_baseline(key, path)
            return {"action": "file_create", "path": path, "evidence": "created", "src_path": None}

        # ---- modified only → write or open (touch) ----
        if "modified" in ops:
            old_size = self._baseline_size(key)
            new_size = self._file_size(path)

            if new_size is None:
                # File gone between event and check — suppress
                return None

            if old_size is None:
                # First time we've seen this file. Snapshot size and suppress.
                # Next genuine modification will be detected correctly.
                self._update_baseline(key, path)
                return None

            if new_size == old_size:
                # Size unchanged → metadata touch, not a content write
                if self._touch_opens:
                    return {"action": "file_open", "path": path, "evidence": "modified_no_size_change", "src_path": None}
                return None   # suppress when real opens come from Event Log 4663

            # Size changed → genuine write
            self._update_baseline(key, path)
            return {"action": "file_write", "path": path, "evidence": "modified", "src_path": None}

        return None

    # ---------------------------------------------------------------- helpers

    def _file_size(self, path: str) -> int | None:
        try:
            return os.path.getsize(path)
        except OSError:
            return None

    def _baseline_size(self, key: str) -> int | None:
        with self._baseline_lock:
            return self._baseline.get(key)

    def _update_baseline(self, key: str, path: str) -> None:
        size = self._file_size(path)
        if size is not None:
            with self._baseline_lock:
                self._baseline[key] = size

    def _find_copy_origin(self, dest_key: str, dest_path: str, dest_size: int) -> str | None:
        """Return path of a baseline file with the same basename + size on a different drive."""
        dest_base  = os.path.basename(dest_key)
        dest_drive = dest_path[:2].upper() if len(dest_path) >= 2 and dest_path[1] == ":" else ""
        with self._baseline_lock:
            for src_key, src_size in self._baseline.items():
                if src_key == dest_key:
                    continue
                if abs(src_size - dest_size) > _COPY_SIZE_TOL:
                    continue
                if os.path.basename(src_key) != dest_base:
                    continue
                src_drive = src_key[1:3].upper() if len(src_key) >= 3 and src_key[1] == ":" else ""
                if src_drive and dest_drive and src_drive == dest_drive:
                    continue   # same drive → not a cross-drive copy
                return src_key
        return None
