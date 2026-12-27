
"""Agentic scenario generator entry point.

Starts the dynamic LLM-based scenario planner and publishes
validated synthetic events to the shared spool.

Real collector events are not generated or modified here.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

from data_agent.common.config import Config
from data_agent.common.metrics import Metrics
from data_agent.common.spool import Spool

from .dynamic_planner import DEFAULT_MALICIOUS_RATIO, DynamicScenarioPlanner
from .identity import DEFAULT_EMAIL_DOMAIN, check_synthetic_identity, reserved_identities

log = logging.getLogger("agentic")

SCENARIO_WINDOW_MINUTES = 60          # dynamic_planner places a scenario in [now - 60 min, now]
STATE_FILE = Path("data/agentic_state.json")


def load_last_end(path: Path = STATE_FILE) -> datetime | None:
    try:
        v = json.loads(path.read_text()).get("last_scenario_end_utc")
        return datetime.fromisoformat(v) if v else None
    except (OSError, ValueError):
        return None


def save_last_end(t: datetime, path: Path = STATE_FILE) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"last_scenario_end_utc": t.isoformat()}))
    except OSError as e:
        log.warning("Could not save scenario state: %s", e)


def wait_seconds(now: datetime, last_end: datetime | None, window_minutes: int = SCENARIO_WINDOW_MINUTES) -> float:
    """Seconds until a new scenario window [now - window, now] starts after the previous scenario's last event."""
    if last_end is None:
        return 0.0
    return max(0.0, (last_end - (now - timedelta(minutes=window_minutes))).total_seconds() + 1.0)


def run(
    cfg: Config,
    spool: Spool,
    metrics: Metrics,
    stop: threading.Event,
) -> None:
    """Run the dynamic synthetic scenario generator."""

    agentic_cfg = getattr(cfg, "agentic_config", {})

    if not agentic_cfg.get("enabled", False):
        log.info("Agentic scenario generator disabled")
        return

    primary_provider = agentic_cfg.get("llm_provider", "groq")
    primary_model = agentic_cfg.get("llm_model", "qwen/qwen3.8-27b")

    fallback_provider = agentic_cfg.get("fallback_provider", "ollama")
    fallback_model = agentic_cfg.get("fallback_model", "llama3.1:8b")
    # tried in order after the primary model and before the fallback, e.g. another NVIDIA model
    backup_models = agentic_cfg.get("backup_models")

    generation_interval = max(
        1,
        int(agentic_cfg.get("generation_interval_seconds", 300)),
    )

    max_events_per_hour = max(
        1,
        int(agentic_cfg.get("rate_limit_events_per_hour", 100)),
    )

    # The generator is its own synthetic employee: never the account/PC watched by the real collectors.
    user = agentic_cfg.get("synthetic_user")
    pc = agentic_cfg.get("synthetic_pc")
    reserved_users, reserved_hosts = reserved_identities(cfg, agentic_cfg)

    try:
        check_synthetic_identity(user, pc, reserved_users, reserved_hosts)
    except ValueError as exc:
        log.error("Agentic generator not started: %s (agentic_config.synthetic_user / synthetic_pc)", exc)
        metrics.inc("agentic.errors")
        return
    user, pc = user.strip().upper(), pc.strip().upper()

    # Check primary provider credentials.
    if primary_provider.lower() == "nvidia":
        api_key_var = agentic_cfg.get("api_key_env_var", "NVIDIA_API_KEY")

        if not os.environ.get(api_key_var):
            log.error(
                "Environment variable %s is missing. "
                "The primary NVIDIA provider cannot start.",
                api_key_var,
            )
            metrics.inc("agentic.errors")
            return

    elif primary_provider.lower() == "groq":
        api_key_var = agentic_cfg.get("api_key_env_var", "GROQ_API_KEY")

        if not os.environ.get(api_key_var):
            log.error(
                "Environment variable %s is missing. "
                "The primary Groq provider cannot start.",
                api_key_var,
            )
            metrics.inc("agentic.errors")
            return

    log.info(
        "Starting dynamic scenario generator | "
        "primary=%s/%s | fallback=%s/%s | user=%s | pc=%s",
        primary_provider,
        primary_model,
        fallback_provider,
        fallback_model,
        user,
        pc,
    )

    try:
        planner = DynamicScenarioPlanner(
            primary_provider=primary_provider,
            primary_model=primary_model,
            fallback_provider=fallback_provider,
            fallback_model=fallback_model,
            backup_models=backup_models,
            reserved_users=reserved_users,
            reserved_hosts=reserved_hosts,
            email_domain=agentic_cfg.get("email_domain", DEFAULT_EMAIL_DOMAIN),
            malicious_ratio=agentic_cfg.get("malicious_ratio", DEFAULT_MALICIOUS_RATIO),
        )
        log.info("LLM chain: %s", " -> ".join(f"{p}/{m}" for p, m in planner.llm_client.chain))
    except Exception:
        log.exception("Failed to initialize dynamic scenario planner")
        metrics.inc("agentic.errors")
        return

    # Rolling hourly event counter.
    event_timestamps: deque[tuple[float, int]] = deque()
    
    # Persistent counter: load from file if exists
    counter_file = Path("data/agentic_event_counter.txt")
    total_events_generated = 0
    
    if counter_file.exists():
        try:
            content = counter_file.read_text().strip()
            if content:  # Only try to convert if file has content
                total_events_generated = int(content)
                log.info(f"Loaded persistent counter: {total_events_generated} events")
            else:
                log.info("Counter file exists but is empty, starting from 0")
        except (ValueError, OSError) as e:
            log.warning(f"Could not load counter file: {e}, starting from 0")
            total_events_generated = 0

    last_end = load_last_end()

    while not stop.is_set():
        try:
            now = datetime.now(timezone.utc)
            date = now.strftime("%Y-%m-%d")

            # scenarios must not overlap: wait until the next window starts after the previous scenario's last event
            pause = wait_seconds(now, last_end)
            if pause > 0:
                log.info("Waiting %.0f s so the next scenario does not overlap the previous one", pause)
                stop.wait(min(pause, 600))
                continue

            log.info(
                "Requesting a dynamic scenario from the LLM for %s@%s",
                user,
                pc,
            )

            events = planner.generate_scenario(
                user=user,
                pc=pc,
                date=date,
                not_before=last_end,
            )

            if not events:
                log.warning("Planner returned no events")
                metrics.inc("agentic.empty_scenarios")

            else:
                # Count only events generated in the previous hour.
                current_time = time.monotonic()

                while (
                    event_timestamps
                    and current_time - event_timestamps[0][0] >= 3600
                ):
                    event_timestamps.popleft()

                current_hour_count = sum(
                    count for _, count in event_timestamps
                )

                if current_hour_count + len(events) > max_events_per_hour:
                    log.warning(
                        "Hourly event limit would be exceeded: "
                        "%d existing + %d new > %d",
                        current_hour_count,
                        len(events),
                        max_events_per_hour,
                    )

                    metrics.inc("agentic.rate_limited")
                else:
                    # Publish only after planner returns a complete
                    # successfully generated scenario.
                    spool.put(events)
                    last_end = max(e.ts_utc for e in events)
                    save_last_end(last_end)

                    event_timestamps.append(
                        (current_time, len(events))
                    )

                    total_events_generated += len(events)
                    
                    # Persist counter to file
                    try:
                        counter_file.parent.mkdir(parents=True, exist_ok=True)
                        counter_file.write_text(str(total_events_generated))
                    except OSError as e:
                        log.warning(f"Could not save counter: {e}")

                    metrics.inc("agentic.scenarios_generated")
                    metrics.inc(
                        "agentic.events_generated",
                        len(events),
                    )
                    metrics.touch("agentic")

                    log.info(
                        "Published %d synthetic events",
                        len(events),
                    )

            stop.wait(generation_interval)

        except KeyboardInterrupt:
            log.info("Agentic generator interrupted")
            break

        except Exception:
            log.exception("Agentic generator failed")
            metrics.inc("agentic.errors")
            stop.wait(60)

    log.info(
        "Agentic generator stopped | total events generated=%d",
        total_events_generated,
    )
