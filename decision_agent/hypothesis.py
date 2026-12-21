"""Step 3: the working hypothesis of a case, decided by code from facts (no score threshold, no LLM).

Checked in this order; the first that holds is the hypothesis, and every fact used is listed in "because":
  insufficient_data    the probability of a real threat is unknown (no calibration with both outcomes yet), or the
                       period has no evidence the model scored with the employee's own card
  phishing_victim      the employee FAILED their latest Phish360 test, and the period shows unusual access
                       (their account may be used by someone who phished it)
  compromised_account  the period STARTS with unusual access, on a computer that is not one of the employee's usual
                       computers (from the Behavior Agent's habits)
  insider              data left (exfiltration stage reached): copies to USB, web uploads, mail to an outside address;
                       "because" says if earlier stages (preparation, collection) came before it in time
  legitimate_change    behaviour changed for a lasting time without data leaving: a new project, a deadline, travel ...
                       (or analysts already judged this employee's same pattern benign)
An unknown fact never supports a hypothesis: an unknown Phish360 result is not "failed", unknown usual computers are
not "a new computer"."""
from __future__ import annotations

import re

HYPOTHESES = ("insufficient_data", "phishing_victim", "compromised_account", "insider", "legitimate_change")
LABEL = {"insufficient_data": "Insufficient data", "phishing_victim": "Phishing victim", "compromised_account": "Compromised account",
         "insider": "Insider", "legitimate_change": "Legitimate change"}
_PC = re.compile(r"\bon (PC[-\w]+|[A-Z][\w-]+)", re.I)


def _stage_order(report: dict) -> list[str]:
    return [s["stage"] for s in sorted(report.get("stages") or [], key=lambda s: s["first_seen"])]


def access_computers(report: dict) -> set[str]:
    out = set()
    for e in report.get("evidence") or []:
        if e.get("stage") == "access":
            m = _PC.search(str(e.get("what") or ""))
            if m:
                out.add(m.group(1).upper())
    return out


def decide(report: dict, ctx: dict, probability: float | None) -> dict:
    stages = _stage_order(report)
    because: list[str] = []
    if probability is None:
        return {"label": "insufficient_data", "because": ["the probability of a real threat is unknown: the calibration "
                                                          "has not seen both a real threat and a benign case yet"]}
    if not report.get("evidence_count"):
        return {"label": "insufficient_data", "because": ["no evidence scored with the employee's own card in this period"]}
    if ctx.get("phish360", {}).get("result") == "failed" and "access" in stages:
        return {"label": "phishing_victim", "because": [f"failed the latest Phish360 test ({ctx['phish360'].get('tested_at') or 'date unknown'})",
                                                        "the period shows unusual access to the account"]}
    usual = {c.upper() for c in ctx.get("usual_computers") or []}
    new_pcs = sorted(access_computers(report) - usual) if usual else []
    if stages and stages[0] == "access" and new_pcs:
        return {"label": "compromised_account", "because": ["the period starts with unusual access",
                                                            f"on computer(s) {', '.join(new_pcs)}, not among the usual ones ({', '.join(sorted(usual))})"]}
    if "exfiltration" in stages:
        before = [s for s in stages[: stages.index("exfiltration")] if s in ("preparation", "collection")]
        n = sum(int(s["evidence"]) for s in report["stages"] if s["stage"] == "exfiltration")
        because.append(f"data left the company: {n} red event{'s' if n != 1 else ''} of copy to USB, web upload or mail to an outside address")
        because.append(f"after {' and '.join(before)} in the same period" if before else "without an earlier preparation or collection stage in this period")
        return {"label": "insider", "because": because}
    benign = [v for v in ctx.get("past_verdicts") or [] if v.get("verdict") == "benign" and set(v.get("stages") or []) >= set(stages)]
    because.append(f"behaviour changed for {report.get('days')} days ({', '.join(stages) or 'no stage'}) without data leaving")
    if benign:
        because.append(f"analysts judged the same pattern benign before ({benign[-1].get('case_id')})")
    return {"label": "legitimate_change", "because": because}
