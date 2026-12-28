
"""Validate generated event scenarios for temporal coherence and schema compliance."""
from __future__ import annotations

import logging
from collections import defaultdict

from data_agent.common.envelope import Event

log = logging.getLogger("validator")


class ScenarioValidator:
    """Validates generated event sequences."""

    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def validate(self, events: list[Event]) -> tuple[bool, list[str]]:
        """Validate event IDs, chronology and event relationships."""
        self.errors = []
        self.warnings = []

        if not events:
            self.errors.append("No events to validate")
            return False, self.errors

        # Detect duplicate event IDs.
        event_ids = [event.event_id for event in events]

        if len(event_ids) != len(set(event_ids)):
            self.errors.append("Duplicate event IDs detected")

        # Group events by user and host.
        by_user_host = defaultdict(list)

        for event in events:
            by_user_host[(event.user, event.host)].append(event)

        for (user, host), user_events in by_user_host.items():

            # Check original event order before sorting.
            self._check_chronological_order(user_events)

            # Sort a copy for relationship validation.
            ordered_events = sorted(
                user_events,
                key=lambda event: event.ts_utc
            )

            self._check_logon_logoff_pairs(
                user, host, ordered_events
            )

            self._check_device_pairs(
                user, host, ordered_events
            )

        valid = len(self.errors) == 0

        if self.errors:
            log.warning("Validation errors: %s", self.errors)

        if self.warnings:
            log.info("Validation warnings: %s", self.warnings)

        return valid, self.errors

    def _check_logon_logoff_pairs(
        self, user: str, host: str, events: list[Event]
    ):
        """Check logon and logoff relationships."""
        active_sessions = []

        for event in events:
            if event.modality != "logon":
                continue

            if event.activity == "Logon":
                active_sessions.append(event.ts_utc)

            elif event.activity == "Logoff":
                if not active_sessions:
                    # an orphan Logoff is out of distribution for the model (CERT rate ~0): reject, do not just warn
                    self.errors.append(
                        f"Logoff without Logon for {user}@{host}"
                    )
                else:
                    logon_time = active_sessions.pop()

                    if event.ts_utc <= logon_time:
                        self.errors.append(
                            f"Logoff before Logon for {user}@{host}"
                        )

        if active_sessions:
            # an open session would make the next scenario's Logon a logon-while-open: reject
            self.errors.append(
                f"Session not closed for {user}@{host}"
            )

    def _check_device_pairs(
        self, user: str, host: str, events: list[Event]
    ):
        """Check USB connection and disconnection relationships."""
        connected_drives = {}

        for event in events:
            if event.modality != "device":
                continue

            drive = event.payload.get("drive", "")

            if event.activity == "Connect":
                if drive in connected_drives:
                    self.warnings.append(
                        f"Drive {drive} already connected for {user}@{host}"
                    )

                connected_drives[drive] = event.ts_utc

            elif event.activity == "Disconnect":
                if drive not in connected_drives:
                    self.warnings.append(
                        f"Disconnect without Connect for drive {drive}"
                    )
                else:
                    connect_time = connected_drives.pop(drive)

                    if event.ts_utc <= connect_time:
                        self.errors.append(
                            f"Disconnect before Connect for drive {drive}"
                        )

        if connected_drives:
            self.warnings.append(
                f"Drives still connected: {list(connected_drives.keys())}"
            )

    def _check_chronological_order(self, events: list[Event]):
        """Detect events that are not in chronological order."""
        previous_time = None

        for event in events:
            if (
                previous_time is not None
                and event.ts_utc < previous_time
            ):
                self.errors.append(
                    f"Non-chronological events: "
                    f"{previous_time} -> {event.ts_utc}"
                )

            previous_time = event.ts_utc

    def get_warnings(self) -> list[str]:
        """Return validation warnings."""
        return self.warnings
