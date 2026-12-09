"""Real-time risk engine: between the Fusion model (event scores) and the Behavior Agent (investigations).

    policy.py      every number of the risk method, in one place (defaults, or the calibrated risk_policy.json)
    calibrate.py   red event -> rarity -> contribution and reliability
    links.py       link keys of an event (same file, USB, external mail domain, web domain)
    store.py       data/pipeline/<dataset>/risk.db (events, audit log, risk states, incidents, evidence, AI findings)
    trigger.py     risk of one employee at a time t (two clocks), conditions A/B/C, state
    incidents.py   open / update / close incidents
    engine.py      process() after every live pass, replay() at the night close
    evaluate.py    choose the thresholds on data (false incidents on normal days, simulated attacks found)

Deterministic: the same scores give the same risk, the same incidents and the same audit log. The LLM is not used here."""
