"""Email agent: monitors email activity via Mailpit HTTP API.

Reads emails from Mailpit's local API to capture:
- Email Send: outgoing emails
- Email Receive: incoming emails

Runs incrementally (saves state to avoid re-reading emails).
Polling interval: 10 seconds.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from data_agent.common.config import Config
from data_agent.common.envelope import Event, make_event_id
from data_agent.common.identity import Identity
from data_agent.common.metrics import Metrics
from data_agent.common.spool import Spool

log = logging.getLogger("email")

# State file to track last read message
STATE_FILE = Path("data/email_agent_state.json")


def load_state() -> dict:
    """Load state from JSON file (tracks last read message ID)."""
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


def parse_mailpit_timestamp(ts_str: str) -> datetime:
    """Parse Mailpit timestamp to UTC datetime.
    Mailpit returns ISO 8601 format: 2024-01-15T10:30:45.123Z
    """
    try:
        # Handle various timestamp formats
        if ts_str.endswith('Z'):
            ts_str = ts_str[:-1] + '+00:00'
        dt = datetime.fromisoformat(ts_str)
        # Ensure timezone aware
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception as e:
        log.warning(f"Could not parse timestamp {ts_str}: {e}")
        return datetime.now(timezone.utc)


def extract_email_address(addr_obj: dict | str) -> str:
    """Extract email address from Mailpit address object or string.
    Mailpit returns: {"Name": "John Doe", "Address": "john@example.com"}
    or just a string "john@example.com"
    """
    if isinstance(addr_obj, dict):
        return addr_obj.get("Address", "")
    elif isinstance(addr_obj, str):
        return addr_obj
    return ""


def extract_email_addresses(addr_list: list | None) -> str:
    """Extract comma-separated email addresses from list."""
    if not addr_list:
        return ""
    
    addresses = []
    for addr in addr_list:
        email = extract_email_address(addr)
        if email:
            addresses.append(email)
    
    return ", ".join(addresses) if addresses else ""


def fetch_mailpit_messages(mailpit_url: str, since_id: str = "") -> list[dict]:
    """Fetch messages from Mailpit API.
    
    Returns list of messages newer than since_id.
    Mailpit API: GET /api/v1/messages
    """
    try:
        client = httpx.Client(timeout=10.0)
        
        # Fetch recent messages (limit 100)
        response = client.get(f"{mailpit_url}/api/v1/messages?limit=100")
        response.raise_for_status()
        
        data = response.json()
        messages = data.get("messages", [])
        
        if not messages:
            return []
        
        # Filter messages newer than since_id
        # Mailpit message IDs are chronological strings
        new_messages = []
        for msg in messages:
            msg_id = msg.get("ID", "")
            if since_id and msg_id <= since_id:
                continue
            new_messages.append(msg)
        
        return new_messages
    
    except httpx.HTTPError as e:
        log.warning(f"Could not fetch from Mailpit: {e}")
        return []
    except Exception as e:
        log.error(f"Mailpit API error: {e}")
        return []


def get_message_details(mailpit_url: str, message_id: str) -> dict | None:
    """Fetch full message details including body and attachments.
    
    Mailpit API: GET /api/v1/message/{id}
    """
    try:
        client = httpx.Client(timeout=10.0)
        response = client.get(f"{mailpit_url}/api/v1/message/{message_id}")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        log.debug(f"Could not fetch message details for {message_id}: {e}")
        return None


def run(cfg: Config, spool: Spool, metrics: Metrics, stop: threading.Event) -> None:
    """Main email agent loop."""
    
    # Get Mailpit URL from config (default to localhost:8025)
    mailpit_url = getattr(cfg, "mailpit_url", "http://localhost:8025").rstrip("/")
    
    log.info(f"Email agent starting - monitoring Mailpit at {mailpit_url}")
    
    # Test connection to Mailpit
    try:
        client = httpx.Client(timeout=5.0)
        response = client.get(f"{mailpit_url}/api/v1/messages?limit=1")
        response.raise_for_status()
        log.info("Successfully connected to Mailpit API")
    except Exception as e:
        log.error(f"Cannot connect to Mailpit at {mailpit_url}: {e}")
        log.error("Email agent will not collect any events")
        log.error("Make sure Mailpit is running: https://github.com/axllent/mailpit")
        return
    
    identity = Identity(cfg.user_map_path)
    poll_interval = 10  # Check every 10 seconds
    
    # Load state (last seen message ID)
    state = load_state()
    last_message_id = state.get("last_message_id", "")
    
    if last_message_id:
        log.info(f"Email agent resuming from message ID: {last_message_id}")
    else:
        log.info("Email agent starting fresh (no previous state)")
    
    log.info(f"Email agent will poll every {poll_interval} seconds")
    
    while not stop.is_set():
        try:
            # Fetch new messages
            messages = fetch_mailpit_messages(mailpit_url, last_message_id)
            
            if not messages:
                # No new messages
                stop.wait(poll_interval)
                continue
            
            log.info(f"Email agent found {len(messages)} new message(s)")
            
            all_events = []
            newest_id = last_message_id
            
            for msg in messages:
                msg_id = msg.get("ID", "")
                if not msg_id:
                    continue
                
                # Get full message details
                details = get_message_details(mailpit_url, msg_id)
                if not details:
                    log.warning(f"Could not fetch details for message {msg_id}")
                    continue
                
                # Extract message data
                from_addr = extract_email_address(details.get("From", {}))
                to_addrs = extract_email_addresses(details.get("To", []))
                cc_addrs = extract_email_addresses(details.get("Cc", []))
                bcc_addrs = extract_email_addresses(details.get("Bcc", []) or [])
                subject = details.get("Subject", "")
                created = details.get("Created", "")
                size = details.get("Size", 0)
                attachments = details.get("Attachments", [])
                has_attachment = len(attachments) > 0
                
                # Parse timestamp
                ts_utc = parse_mailpit_timestamp(created)
                
                # Determine user (extract from email address)
                # For from_addr: user1@example.com -> USER1
                user_name = from_addr.split("@")[0] if from_addr else cfg.host
                user = identity.user_id(user_name)
                
                # Build payload matching synthetic email event structure
                payload = {
                    "to": to_addrs,
                    "from": from_addr,
                    "subject": subject,
                    "size_bytes": size,
                    "has_attachment": has_attachment,
                    "message_id": msg_id,
                }
                
                # Add CC if present
                if cc_addrs:
                    payload["cc"] = cc_addrs
                if bcc_addrs:
                    payload["bcc"] = bcc_addrs
                
                # Add attachment info if present
                if has_attachment:
                    payload["attachment_count"] = len(attachments)
                    payload["attachment_names"] = [att.get("FileName", "") for att in attachments]
                
                # Determine activity: Send or Receive
                # Simple heuristic: if from_addr contains cfg.host domain, it's a Send
                # Otherwise it's a Receive
                # This can be improved based on your setup
                activity = "Email Send"  # Default to Send for Mailpit (usually captures outgoing)
                
                # Create event
                event_id = make_event_id("mailpit", cfg.host, msg_id, from_addr, to_addrs, ts_utc.isoformat())
                
                ev = Event(
                    event_id=event_id,
                    modality="email",
                    host=cfg.host,
                    user=user,
                    ts_utc=ts_utc,
                    activity=activity,
                    source="mailpit",
                    payload=payload
                )
                
                all_events.append(ev)
                
                # Track newest message ID
                if msg_id > newest_id:
                    newest_id = msg_id
                
                # Log each email
                log.info(f"{activity}: {subject[:50]} (from {from_addr} to {to_addrs})")
            
            # Spool all events
            if all_events:
                spool.put(all_events)
                metrics.inc("email.collected", len(all_events))
                metrics.touch("email")
                log.info(f"Email: Captured {len(all_events)} event(s)")
            
            # Update state
            if newest_id and newest_id != last_message_id:
                last_message_id = newest_id
                state["last_message_id"] = last_message_id
                save_state(state)
            
            # Wait before next poll
            stop.wait(poll_interval)
        
        except Exception as e:
            log.error(f"Email agent error: {e}", exc_info=True)
            metrics.inc("email.errors")
            time.sleep(5)
