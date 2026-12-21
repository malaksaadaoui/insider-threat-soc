"""Step 4: risk = calibrated probability x impact + urgency (cost units of config/decision.yaml).

  probability p   calibration.py (fitted on labelled cases, leave-one-out); None = unknown
  impact I        data_sensitivity_impact[sensitivity] x privilege_multiplier[privilege]   (business inputs; an
                  unknown sensitivity or privilege counts as the highest level, context.impact_levels)
  urgency U       p x I x activity, where activity in [0, 1] is measured, not chosen:
                    recency   0.5 ** (hours since the last evidence / short half-life of the risk policy's fast clock)
                    progress  stages reached in order / 4 (access -> preparation -> collection -> exfiltration)
                    activity = recency x progress   (an attack that is still going and far along cannot wait)
  risk R          p x I + U
With p unknown, R is unknown (the action step then hands the case to a human)."""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from cyberia.behavior_agent.behavior_score import STAGES
from decision_agent.calibration import features
from decision_agent.context import impact_levels


def compute(report: dict, ctx: dict, prob: dict, cfg: dict, now: datetime, short_half_life_hours: float) -> dict:
    v = cfg["values"]
    sens, priv, notes = impact_levels(ctx)
    si, pm = v["data_sensitivity_impact"].get(sens), v["privilege_multiplier"].get(priv)
    impact = None if si is None or pm is None else round(si * pm, 4)
    last = report.get("last_evidence_at")
    hours = max(0.0, (now - pd.Timestamp(last).to_pydatetime()).total_seconds() / 3600.0) if last else None
    recency = 0.5 ** (hours / short_half_life_hours) if hours is not None else 0.0
    progress = (report.get("stages_in_order") or 0) / len(STAGES)
    activity = recency * progress
    p = prob.get("p")
    if p is None or impact is None:
        risk = urgency = None
    else:
        urgency = round(p * impact * activity, 4)
        risk = round(p * impact + urgency, 4)
    return {"probability": p, "probability_status": prob.get("status"), "calibration_inputs": features(report),
            "calibration": {k: prob.get(k) for k in ("n", "n_threat", "n_benign", "sources", "leave_one_out")},
            "impact": impact, "impact_inputs": {"data_sensitivity": sens, "privilege": priv, "sensitivity_impact": si,
                                                "privilege_multiplier": pm, "assumptions": notes},
            "urgency": urgency, "urgency_inputs": {"hours_since_last_evidence": round(hours, 1) if hours is not None else None,
                                                   "recency": round(recency, 4), "stage_progress": round(progress, 2),
                                                   "activity": round(activity, 4), "short_half_life_hours": short_half_life_hours},
            "risk": risk, "formula": "risk = p x impact + urgency;  urgency = p x impact x recency x stage progress"}
