"""Continuous simulated population (behavior_agent/simulate/population.py) as a Data Agent agent.

Started by data_agent/run_agents.py when "population" is in `agents`. It writes to the same spool as the real collectors
(spool -> shipper -> server -> raw_events.db), so the simulated employees enter the one shared dataset.

First start: the population begins `history_days` before today and its history is generated day by day for all
employees together; afterwards every `interval_seconds` it generates the days that have begun and releases the events
whose time has passed, so activity keeps arriving in real time. The state (employees, habits, scenario progress,
random generators) is saved after every release, so a restart continues the same timelines (event ids are
deterministic: anything re-sent after a crash is ignored by the server).

config.json:
  "population_config": {"enabled": true, "employees": 4, "insiders": 2, "history_days": 60, "period_days": 120,
                         "seed": 2026, "interval_seconds": 60, "state_path": "data/population_state.pkl"}
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from behavior_agent.simulate.population import Population

log = logging.getLogger("population")
BATCH = 2000


def load_or_create(pc: dict) -> Population:
    state = Path(pc.get("state_path", "data/population_state.pkl"))
    if state.exists():
        pop = Population.load(state)
        log.info("population resumed from %s: %s, next day %s", state, pop.config, pop.next_day)
        return pop
    pop = Population(n_employees=int(pc.get("employees", 4)), seed=int(pc.get("seed", 2026)), start=pc.get("start"),
                     history_days=int(pc.get("history_days", 60)), period_days=int(pc.get("period_days", 120)),
                     insiders=int(pc.get("insiders", 2)), file_profile=pc.get("file_profile", "windows"))
    log.info("new population %s\n%s", pop.config, pop.schedule().to_string(index=False))
    return pop


def step(pop: Population, spool, now: datetime | None = None) -> int:
    """Generate what has happened by `now`, put it in the spool. Returns the number of events released."""
    events = pop.advance(now or datetime.now(timezone.utc))
    for i in range(0, len(events), BATCH):
        spool.put(events[i:i + BATCH])
    return len(events)


def run(cfg, spool, metrics, stop: threading.Event) -> None:
    pc = getattr(cfg, "population_config", {}) or {}
    if not pc.get("enabled", False):
        log.info("population generator disabled")
        return
    state = Path(pc.get("state_path", "data/population_state.pkl"))
    interval = max(5, int(pc.get("interval_seconds", 60)))
    pop = load_or_create(pc)
    while not stop.is_set():
        n = step(pop, spool)
        pop.save(state)                       # after the spool accepted the events
        if n:
            metrics.inc("population.events", n)
            log.info("population: %d events released (generated through %s, %d buffered)", n,
                     (pop.start + timedelta(days=pop.next_day - 1)).date(), len(pop.buffer))
        stop.wait(interval)
