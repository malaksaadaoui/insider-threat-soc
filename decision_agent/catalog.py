"""The only actions a recommendation may contain, and the security constraints on them.

The LLM chooses among these ids; it cannot invent an action, a command or a target. Each action has:
  kind        observe  - no effect on the employee                (allowed for any priority)
              human    - a person acts (review, inform)          (allowed for any priority)
              contain  - reversible restriction                  (P1, P2 only)
              strong   - hard to undo, affects the person's work (P1 only)
  target      what it applies to, which must come from the case's own facts (never from the LLM's imagination):
              user     - the employee of the case
              computer - one of the employee's computers seen in the case
              domain   - an external domain that RECEIVED data in the case (never the company's own domain)
              none
Every action needs the administrator's approval before the Response Agent runs it (nothing runs automatically)."""
from __future__ import annotations

PRIORITIES = {"P1": "act now", "P2": "today", "P3": "this week", "P4": "no action needed"}
CONFIDENCE = ("low", "medium", "high")
KIND_MAX_PRIORITY = {"observe": 4, "human": 4, "contain": 2, "strong": 1}     # contain: P1-P2 only; strong: P1 only
MAX_ACTIONS = 8

ACTIONS = {
    "review_case":        {"title": "Review the case and decide a verdict", "kind": "human", "target": "user"},
    "preserve_evidence":  {"title": "Preserve the evidence of the case (export + raw logs)", "kind": "observe", "target": "user"},
    "increase_monitoring": {"title": "Put the employee on the watchlist", "kind": "observe", "target": "user"},
    "notify_security":    {"title": "Notify the security lead", "kind": "human", "target": "user"},
    "inform_manager":     {"title": "Inform the employee's manager", "kind": "human", "target": "user"},
    "block_usb_storage":  {"title": "Block USB storage on a computer", "kind": "contain", "target": "computer", "needs": "usb"},
    "block_domain":       {"title": "Block uploads and mail to a domain", "kind": "contain", "target": "domain"},
    "suspend_account":    {"title": "Suspend the employee's account", "kind": "strong", "target": "user"},
}
