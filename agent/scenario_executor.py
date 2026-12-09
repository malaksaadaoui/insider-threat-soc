
"""Validate and execute complete LLM-generated scenario plans."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

ACTION_MAP = {
    "logon": ("generate_logon_event", "Logon"),
    "logoff": ("generate_logon_event", "Logoff"),

    "device_connect": ("generate_device_event", "Connect"),
    "device_disconnect": ("generate_device_event", "Disconnect"),

    "file_open": ("generate_file_event", "file_open"),
    "file_write": ("generate_file_event", "file_write"),
    "file_copy": ("generate_file_event", "file_copy"),
    "file_delete": ("generate_file_event", "file_delete"),

    "http_visit": ("generate_http_event", "WWW Visit"),
    "http_download": ("generate_http_event", "WWW Download"),
    
    "email_send": ("generate_email_event", "Email Send"),
    "email_receive": ("generate_email_event", "Email Receive"),
}

REQUIRED_DETAILS = {
    "device_connect": ["drive"],
    "device_disconnect": ["drive"],
    "file_open": ["path"],
    "file_write": ["path"],
    "file_copy": ["path"],
    "file_delete": ["path"],
    "http_visit": ["url", "domain"],
    "http_download": ["url", "domain"],
    "email_send": ["to", "from_addr"],
    "email_receive": ["to", "from_addr"],
}


class ScenarioPlanError(ValueError):
    """Raised when a scenario plan is invalid."""


class ScenarioExecutor:

    def __init__(self, generator):
        self.generator = generator

    @staticmethod
    def _parse_timestamp(value):
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except ValueError as exc:
                raise ScenarioPlanError("Invalid base timestamp.") from exc

        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ScenarioPlanError("Timestamp must include a timezone.")

        return value.astimezone(timezone.utc)

    @staticmethod
    def validate_plan(plan):
        if not isinstance(plan, dict):
            raise ScenarioPlanError("Plan must be a dictionary.")

        for field in ("scenario_type", "objective", "user", "pc", "steps"):
            if field not in plan:
                raise ScenarioPlanError(f"Missing field: {field}")

        if plan["scenario_type"] not in ("normal", "malicious"):
            raise ScenarioPlanError("Invalid scenario_type.")

        for field in ("objective", "user", "pc"):
            if not isinstance(plan[field], str) or not plan[field].strip():
                raise ScenarioPlanError(f"Invalid {field}.")

        if not isinstance(plan["steps"], list) or not plan["steps"]:
            raise ScenarioPlanError("Plan must contain steps.")

        previous_offset = -1
        connected_drives = set()

        for index, step in enumerate(plan["steps"]):
            if not isinstance(step, dict):
                raise ScenarioPlanError(f"Invalid step {index}.")

            action = step.get("action")
            if not isinstance(action, str) or action not in ACTION_MAP:
                raise ScenarioPlanError(f"Unsupported action at step {index}.")

            offset = step.get("offset_minutes")
            if (
                isinstance(offset, bool)
                or not isinstance(offset, (int, float))
                or not math.isfinite(offset)
                or offset < 0
                or offset > 60
                or offset < previous_offset
            ):
                raise ScenarioPlanError(
                    f"Invalid timestamp offset at step {index}. "
                    f"Must be 0-60 minutes and chronological."
                )

            previous_offset = offset
            details = step.get("details", {})

            if not isinstance(details, dict):
                raise ScenarioPlanError(f"Invalid details at step {index}.")

            missing = [
                field for field in REQUIRED_DETAILS.get(action, [])
                if not isinstance(details.get(field), str)
                or not details[field].strip()
            ]
            if missing:
                raise ScenarioPlanError(
                    f"Step {index} ({action}) missing: {missing}"
                )

            if action.startswith("file_"):
                for field in ("to_removable", "from_removable"):
                    if field in details and not isinstance(details[field], bool):
                        raise ScenarioPlanError(
                            f"Step {index}: {field} must be boolean."
                        )

            if action == "device_connect":
                drive = details["drive"].upper()
                if drive in connected_drives:
                    raise ScenarioPlanError(f"Drive {drive} is already connected.")
                connected_drives.add(drive)

            elif action == "device_disconnect":
                drive = details["drive"].upper()
                if drive not in connected_drives:
                    raise ScenarioPlanError(
                        f"Drive {drive} disconnected without being connected."
                    )
                connected_drives.remove(drive)

            elif action == "file_copy" and details.get("to_removable", False):
                drive = details.get("drive", "").upper()
                if not drive or drive not in connected_drives:
                    raise ScenarioPlanError(
                        f"USB copy at step {index} requires a connected drive."
                    )

        if connected_drives:
            raise ScenarioPlanError(
                f"Scenario ends with connected drives: {sorted(connected_drives)}"
            )

    def execute_plan(self, plan, base_timestamp):
        self.validate_plan(plan)
        base_time = self._parse_timestamp(base_timestamp)

        user = plan["user"].strip().upper()
        pc = plan["pc"].strip().upper()
        events = []

        for index, step in enumerate(plan["steps"]):
            action = step["action"]
            details = step.get("details", {})
            method_name, activity = ACTION_MAP[action]

            timestamp = (
                base_time + timedelta(minutes=step["offset_minutes"])
            ).isoformat()

            arguments = {
                "activity": activity,
                "timestamp_iso": timestamp,
                "user": user,
                "pc": pc,
            }

            if action.startswith("file_"):
                arguments.update({
                    "path": details["path"],
                    "to_removable": details.get("to_removable", False),
                    "from_removable": details.get("from_removable", False),
                    "process": details.get("process", "explorer.exe"),
                    "drive": details.get("drive", ""),
                })

            elif action.startswith("device_"):
                arguments.update({
                    "drive": details["drive"],
                    "volume_name": details.get("volume_name", "USB_DRIVE"),
                    "volume_serial": details.get("volume_serial", "00000000"),
                    "size_bytes": details.get("size_bytes", 16000000000),
                })

            elif action.startswith("http_"):
                arguments.update({
                    "url": details["url"],
                    "domain": details["domain"],
                    "browser": details.get("browser", "chrome"),
                })

            elif action.startswith("email_"):
                arguments.update({
                    "to": details["to"],
                    "from_addr": details["from_addr"],
                    "subject": details.get("subject", ""),
                    "size_bytes": details.get("size_bytes", 5000),
                    "has_attachment": details.get("has_attachment", False),
                })

            elif action in ("logon", "logoff"):
                arguments["logon_type"] = details.get("logon_type", 2)

            try:
                method = getattr(self.generator, method_name)
                event = method(**arguments)
                if event is None:
                    raise ValueError("Generator returned None.")
                events.append(event)

            except Exception as exc:
                raise ScenarioPlanError(
                    f"Execution failed at step {index} ({action}): {exc}"
                ) from exc

        return events
