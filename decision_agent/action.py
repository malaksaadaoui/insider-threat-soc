"""Step 5: the action with the lowest expected cost, within SOC capacity. No threshold: only config/decision.yaml.

Expected cost of action a (cost units):
    EC(a) = cost[a] + (1 - p) x disruption_if_benign[a] + residual_risk[a] x risk
  (what the action costs anyway + what it costs if the employee is innocent + the part of the risk it leaves)
Capacity: an action takes analyst_minutes[a]; the minutes still free today are the SOC capacity minus what today's
earlier decisions of OTHER cases already use. An action that does not fit is not chosen; the cheapest one that fits is,
and the decision says which action it would have been with free capacity ("capacity_limited").
Status: an action that requires approval (strong_containment ALWAYS) is "pending_approval": the Response Agent must
wait for a human. Others are "proposed".
Unknown probability or missing business inputs: expected costs cannot be computed, so the case goes to a human
(notify_analyst, or a ticket if no analyst minute is left). Unknown is never "monitor": it is never treated as safe."""
from __future__ import annotations

from decision_agent.config import ACTIONS


def expected_costs(p: float, risk: float, actions: dict) -> dict:
    return {a: round(actions[a]["cost"] + (1 - p) * actions[a]["disruption_if_benign"] + actions[a]["residual_risk"] * risk, 4)
            for a in ACTIONS}


def choose(rk: dict, cfg: dict, minutes_free: float | None) -> dict:
    acts = cfg["values"]["actions"]
    status_of = lambda a: "pending_approval" if acts[a]["requires_approval"] else "proposed"
    fits = lambda a: minutes_free is None or acts[a]["analyst_minutes"] is None or acts[a]["analyst_minutes"] <= minutes_free
    p, risk = rk.get("probability"), rk.get("risk")
    numbers_ok = all(acts[a][f] is not None for a in ACTIONS for f in ("cost", "disruption_if_benign", "residual_risk"))
    if p is None or risk is None or not numbers_ok:
        why = ("probability unknown" if p is None else "impact unknown (business input missing)" if risk is None
               else "action costs missing (business inputs)")
        a = "notify_analyst" if fits("notify_analyst") else "ticket"
        return {"chosen": a, "status": status_of(a), "rule": f"{why}: a human decides (unknown is never treated as safe)",
                "expected_costs": None, "preferred_with_free_capacity": "notify_analyst", "capacity_limited": a != "notify_analyst",
                "analyst_minutes": acts[a]["analyst_minutes"]}
    ec = expected_costs(p, risk, acts)
    order = sorted(ACTIONS, key=lambda a: (ec[a], ACTIONS.index(a)))
    best = order[0]
    chosen = next((a for a in order if fits(a)), "monitor")
    return {"chosen": chosen, "status": status_of(chosen), "rule": "lowest expected cost within SOC capacity",
            "expected_costs": ec, "preferred_with_free_capacity": best, "capacity_limited": chosen != best,
            "analyst_minutes": acts[chosen]["analyst_minutes"]}
