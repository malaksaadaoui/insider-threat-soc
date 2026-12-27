"""Start the enabled agents + the shipper in one process.      python -m data_agent.run_agents --config config/config.json
Run it as SYSTEM (the Security log needs privilege), e.g. a scheduled task 'at startup' under the SYSTEM account."""
from __future__ import annotations

import argparse
import importlib
import logging
import signal
import threading

from dotenv import load_dotenv

from data_agent.common.config import Config
from data_agent.common.metrics import Metrics
from data_agent.common.shipper import Shipper
from data_agent.common.spool import Spool

log = logging.getLogger("run")

# Load environment variables from .env file before anything else
load_dotenv()


def supervise(name: str, fn, stop: threading.Event, metrics: Metrics) -> None:
    """Restart an agent that crashes (after a pause) and count the restarts, so a crash is visible in the heartbeat."""
    while not stop.is_set():
        try:
            fn()
            return
        except Exception as e:
            # Log but don't crash for missing audit policy errors
            if "operation identifier is not valid" in str(e).lower():
                log.warning("agent %s: Windows audit policy may not be enabled. Retrying in 30s...", name)
                metrics.inc(f"{name}.audit_policy_errors")
            else:
                log.exception("agent %s crashed", name)
                metrics.inc(f"{name}.crashes")
            stop.wait(30)  # Increased wait time


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config/config.json"); a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config.load(a.config)
    spool, metrics, stop = Spool(cfg.spool_path, cfg.spool_max_rows), Metrics(), threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: stop.set())
    threads = [threading.Thread(target=Shipper(spool, cfg.server_url, cfg.token, cfg.host, metrics).run_forever, args=(stop,), name="shipper", daemon=True)]
    for name in cfg.agents:
        # Dynamic loading: collectors for real agents, agent for agentic agent
        if name in ["file", "logon", "device", "http", "email"]:
            mod = importlib.import_module(f"data_agent.collectors.{name}_agent")
        elif name == "agentic":
            mod = importlib.import_module("data_agent.synthetic.agentic_agent")
        elif name == "population":
            mod = importlib.import_module("data_agent.synthetic.population_agent")
        else:
            log.error("Unknown agent: %s", name)
            continue
        threads.append(threading.Thread(target=supervise, args=(name, lambda m=mod: m.run(cfg, spool, metrics, stop), stop, metrics), name=name, daemon=True))
    for t in threads:
        t.start()
    log.info("running on %s: agents=%s -> %s", cfg.host, cfg.agents, cfg.server_url)
    stop.wait()
    for t in threads:
        t.join(timeout=5)


if __name__ == "__main__":
    main()
