"""Decision Agent: for every SUSPICIOUS case (an employee with open incidents; never normal activity), the LLM analyses
the case and proposes a recommendation: priority, summary, rationale and actions. Python validates it against fixed
security constraints (catalog.py, validate.py); the administrator approves or rejects it on the dashboard; only approved
actions are passed to the Response Agent (response_agent/). The risk engine, the Behavior Agent, scores and incidents are
read, never changed. Documentation: docs/DECISION_AGENT.md"""
