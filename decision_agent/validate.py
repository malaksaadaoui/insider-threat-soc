"""Python validation of the LLM's recommendation: security constraints, not the decision.

The LLM decides the priority and the actions; these checks only refuse what is unsafe or ungrounded. A refused answer
is sent back to the LLM with the reasons (at most 3 attempts); after that the recommendation is marked "failed" and the
case simply waits for a human (nothing falls back to a rule-made priority).

  structure      the keys, priority P1-P4, confidence low/medium/high, at most MAX_ACTIONS actions
  catalog        every action id is in catalog.ACTIONS: the LLM cannot invent an action or a command
  proportion     contain actions only for P1-P2, strong actions only for P1 with high confidence and data that left;
                 P4 = no action beyond review
  targets        every target comes from the case's own facts (allowed_targets): the employee, their computers, the
                 external domains that received data. Never the company's own domain, never another person, never a
                 protected domain or user (config/decision_agent.json: approved partners, break-glass accounts)
  grounding      block_usb_storage only if data left by USB; a human review is always part of the recommendation
  wording        no verdict words ("is malicious", "proves" ...), no number that is not in the package"""
from __future__ import annotations

from behavior_agent.event_explain import wording_errors
from decision_agent.catalog import ACTIONS, CONFIDENCE, KIND_MAX_PRIORITY, MAX_ACTIONS, PRIORITIES

KEYS = ("priority", "confidence", "summary", "rationale", "innocent_explanation", "actions", "what_would_change_it")


def validate(ans: dict, pk: dict) -> list[str]:
    errs = [f"missing key {k}" for k in KEYS if k not in ans]
    if errs:
        return errs
    pr, conf = ans["priority"], ans["confidence"]
    if pr not in PRIORITIES:
        errs.append(f"priority must be one of {list(PRIORITIES)}")
    if conf not in CONFIDENCE:
        errs.append(f"confidence must be one of {list(CONFIDENCE)}")
    acts = ans["actions"]
    if not isinstance(acts, list) or not all(isinstance(a, dict) for a in acts):
        return errs + ["actions must be a list of objects {id, target, why}"]
    if len(acts) > MAX_ACTIONS:
        errs.append(f"at most {MAX_ACTIONS} actions")
    level = int(pr[1]) if pr in PRIORITIES else 4
    allowed = pk["allowed_targets"]
    left = pk["data_left"]
    seen = set()
    for a in acts:
        aid, tgt = a.get("id"), str(a.get("target") or "")
        spec = ACTIONS.get(aid)
        if spec is None:
            errs.append(f"unknown action {aid!r}: use only {list(ACTIONS)}"); continue
        if (aid, tgt) in seen:
            errs.append(f"duplicate action {aid} {tgt}"); continue
        seen.add((aid, tgt))
        if level > KIND_MAX_PRIORITY[spec["kind"]]:
            errs.append(f"{aid} ({spec['kind']}) is not allowed for {pr}")
        if tgt not in allowed.get(spec["target"], []):
            errs.append(f"{aid}: target {tgt!r} is not an allowed {spec['target']} of this case {allowed.get(spec['target'], [])}")
        if spec.get("needs") == "usb" and not left["by_channel"].get("usb"):
            errs.append(f"{aid}: no data left by USB in this case")
        if spec["kind"] == "strong" and (conf != "high" or not left["events"]):
            errs.append(f"{aid} needs high confidence and data that left the company")
        if not str(a.get("why") or "").strip():
            errs.append(f"{aid}: give a short 'why'")
    if not any(a.get("id") == "review_case" for a in acts):
        errs.append("include review_case: a person always reviews the case")
    if not isinstance(ans["rationale"], list) or not ans["rationale"]:
        errs.append("rationale must be a non-empty list of reasons")
    return errs + wording_errors(ans, pk)


def normalise(ans: dict, pk: dict) -> dict:
    """The stored recommendation: titles and kinds come from the catalog (never from the LLM's text)."""
    return {"priority": ans["priority"], "meaning": PRIORITIES[ans["priority"]], "confidence": ans["confidence"],
            "summary": str(ans["summary"]), "rationale": [str(x) for x in ans["rationale"]],
            "innocent_explanation": str(ans["innocent_explanation"]), "what_would_change_it": [str(x) for x in ans["what_would_change_it"] or []],
            "actions": [{"id": a["id"], "title": ACTIONS[a["id"]]["title"], "kind": ACTIONS[a["id"]]["kind"], "target": str(a["target"]),
                         "why": str(a["why"])[:300]} for a in ans["actions"]]}
