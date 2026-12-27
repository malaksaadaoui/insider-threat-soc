"""Response Agent: executes ONLY the actions the administrator approved (decision_agent.agent.decide), and records each
one in the audit log (risk.db: actions). Nothing here can run an action that was not approved: execute_approved() reads
the approved rows of an approved recommendation, and execute() refuses anything else.

    observe   real:    preserve evidence (a copy of the case's evidence and raw events, with SHA-256), watchlist
    human     real:    a task recorded for a person (review, notify the security lead, inform the manager)
    contain   DRY-RUN: the exact command that would run is recorded, nothing is changed on any computer
    strong    DRY-RUN: same (account suspension)
Real execution of containment is not enabled in this version (docs/DECISION_AGENT.md, "Response Agent")."""
