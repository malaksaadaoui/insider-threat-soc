"""Convert tool call outputs to validated Event objects.

Takes structured data from LLM tool calls and builds Event objects
that match the existing schema and preprocessing expectations.
"""
from __future__ import annotations

import logging
from datetime import datetime

from data_agent.common.envelope import Event, make_event_id

log = logging.getLogger("synthetic_generator")


class SyntheticEventGenerator:
    """Builds Event objects from tool call results."""
    
    def __init__(self, scenario_name: str = "unknown", label: str = "normal",
                 scenario_id: str = "", objective: str = ""):
        self.scenario_name = scenario_name
        self.label = label  # "normal" or "malicious"
        self.scenario_id = scenario_id   # groups the events of one scenario (ground truth for evaluation)
        self.objective = objective       # what the scenario was meant to do, stored with every event
        self.event_counter = 0
        self.generated_events = []  # Track all generated events

    def _scenario_meta(self) -> dict:
        meta = {}
        if self.scenario_id:
            meta["_scenario_id"] = self.scenario_id
        if self.objective:
            meta["_objective"] = self.objective
        return meta

    def generate_file_event(self, activity: str, timestamp_iso: str, user: str, pc: str,
                           path: str, to_removable: bool, from_removable: bool,
                           process: str = "explorer.exe", drive: str = "", **kwargs) -> Event:
        """Generate a file event from tool call."""
        self.event_counter += 1
        
        # Parse timestamp
        ts_utc = datetime.fromisoformat(timestamp_iso)
        
        # Map activity to activity name (tool uses underscore format)
        activity_map = {
            "file_open": "File Open",
            "file_write": "File Write", 
            "file_copy": "File Copy",
            "file_delete": "File Delete"
        }
        activity_display = activity_map.get(activity, activity.replace("_", " ").title())
        
        # Build payload matching real file_agent structure
        payload = {
            "path": path,
            "process": process,
            "to_removable": to_removable,
            "from_removable": from_removable,
            "_synthetic": True,
            "_scenario": self.scenario_name,
            "_label": self.label,
            **self._scenario_meta(),
            "_generated_at": datetime.now().isoformat()
        }
        
        if drive:
            payload["drive"] = drive
        
        # Create event ID (deterministic based on inputs)
        event_id = make_event_id("llm", self.scenario_name, self.event_counter, 
                                 user, pc, timestamp_iso, path, activity)
        
        event = Event(
            event_id=event_id,
            modality="file",
            host=pc.upper(),
            user=user.upper(),
            ts_utc=ts_utc,
            activity=activity_display,
            source=f"llm_agent:{self.scenario_name}",
            payload=payload
        )
        
        log.info(f"Generated file event: {activity_display} - {path}")
        self.generated_events.append(event)
        return event
    
    def generate_logon_event(self, activity: str, timestamp_iso: str, user: str, pc: str,
                            logon_type: int = 2, **kwargs) -> Event:
        """Generate a logon event from tool call."""
        self.event_counter += 1
        
        ts_utc = datetime.fromisoformat(timestamp_iso)
        
        payload = {
            "logon_type": logon_type,
            "_synthetic": True,
            "_scenario": self.scenario_name,
            "_label": self.label,
            **self._scenario_meta(),
            "_generated_at": datetime.now().isoformat()
        }
        
        event_id = make_event_id("llm", self.scenario_name, self.event_counter,
                                 user, pc, timestamp_iso, activity)
        
        event = Event(
            event_id=event_id,
            modality="logon",
            host=pc.upper(),
            user=user.upper(),
            ts_utc=ts_utc,
            activity=activity,  # "Logon" or "Logoff" - exact as required
            source=f"llm_agent:{self.scenario_name}",
            payload=payload
        )
        
        log.info(f"Generated logon event: {activity} for {user} on {pc}")
        self.generated_events.append(event)
        return event
    
    def generate_device_event(self, activity: str, timestamp_iso: str, user: str, pc: str,
                             drive: str, volume_name: str = "USB_DRIVE",
                             volume_serial: str = "00000000", size_bytes: int = 16000000000,
                             **kwargs) -> Event:
        """Generate a device event from tool call."""
        self.event_counter += 1
        
        ts_utc = datetime.fromisoformat(timestamp_iso)
        
        # Build payload matching real device_agent structure
        payload = {
            "drive": drive,
            "drive_type": 2,  # Removable
            "volume_name": volume_name,
            "volume_serial": volume_serial,
            "size_bytes": size_bytes,
            "removable": True,
            "interface": "USB",
            "_synthetic": True,
            "_scenario": self.scenario_name,
            "_label": self.label,
            **self._scenario_meta(),
            "_generated_at": datetime.now().isoformat()
        }
        
        event_id = make_event_id("llm", self.scenario_name, self.event_counter,
                                 user, pc, timestamp_iso, drive, activity)
        
        event = Event(
            event_id=event_id,
            modality="device",
            host=pc.upper(),
            user=user.upper(),
            ts_utc=ts_utc,
            activity=activity,  # "Connect" or "Disconnect"
            source=f"llm_agent:{self.scenario_name}",
            payload=payload
        )
        
        log.info(f"Generated device event: {activity} - {drive}")
        self.generated_events.append(event)
        return event
    
    def generate_http_event(self, activity: str, timestamp_iso: str, user: str, pc: str,
                           url: str, domain: str, browser: str = "chrome", **kwargs) -> Event:
        """Generate an HTTP event from tool call."""
        self.event_counter += 1
        
        ts_utc = datetime.fromisoformat(timestamp_iso)
        
        payload = {
            "url": url,
            "domain": domain,
            "browser": browser,
            "_synthetic": True,
            "_scenario": self.scenario_name,
            "_label": self.label,
            **self._scenario_meta(),
            "_generated_at": datetime.now().isoformat()
        }
        
        event_id = make_event_id("llm", self.scenario_name, self.event_counter,
                                 user, pc, timestamp_iso, url)
        
        event = Event(
            event_id=event_id,
            modality="http",
            host=pc.upper(),
            user=user.upper(),
            ts_utc=ts_utc,
            activity=activity,  # "WWW Visit" or "WWW Download"
            source=f"llm_agent:{self.scenario_name}",
            payload=payload
        )
        
        log.info(f"Generated HTTP event: {activity} - {domain}")
        self.generated_events.append(event)
        return event
    
    def generate_email_event(self, activity: str, timestamp_iso: str, user: str, pc: str,
                            to: str, from_addr: str, subject: str = "", size_bytes: int = 5000,
                            has_attachment: bool = False, **kwargs) -> Event:
        """Generate an email event from tool call."""
        self.event_counter += 1
        
        ts_utc = datetime.fromisoformat(timestamp_iso)
        
        payload = {
            "to": to,
            "from": from_addr,
            "subject": subject,
            "size_bytes": size_bytes,
            "has_attachment": has_attachment,
            "_synthetic": True,
            "_scenario": self.scenario_name,
            "_label": self.label,
            **self._scenario_meta(),
            "_generated_at": datetime.now().isoformat()
        }
        
        event_id = make_event_id("llm", self.scenario_name, self.event_counter,
                                 user, pc, timestamp_iso, to, subject)
        
        event = Event(
            event_id=event_id,
            modality="email",
            host=pc.upper(),
            user=user.upper(),
            ts_utc=ts_utc,
            activity=activity,  # "Email Send" or "Email Receive"
            source=f"llm_agent:{self.scenario_name}",
            payload=payload
        )
        
        log.info(f"Generated email event: {activity} - {subject[:50]}")
        self.generated_events.append(event)
        return event
    
    