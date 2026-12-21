"""Risk & Decision Agent (CYBERIA): from each Behavior Agent report to a case, a hypothesis, a risk and an action.

  config.py       business inputs (config/decision.yaml): the only numbers; "to fill" when unknown
  context.py      step 2: role, privilege, data sensitivity, past verdicts, Phish360, data status (unknown != safe)
  hypothesis.py   step 3: insider / compromised account / phishing victim / legitimate change / insufficient data
  calibration.py  step 4: probability of a real threat, fitted on labelled cases (leave-one-out)
  risk.py         step 4: risk = probability x impact + urgency
  action.py       step 5: lowest expected cost within SOC capacity; strong actions pending approval
  store.py        decision.db: cases, decision revisions, hash-chained audit log, labelled cases, feedback
  agent.py        event-driven orchestration (steps 1, 7), CLI

The agent decides by code. No LLM is used (step 6, the explanation, is not built yet)."""
