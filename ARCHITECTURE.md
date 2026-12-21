# CYBERIA architecture

How the parts fit, where each one writes, and the rules each one keeps. For setup and commands, see `README.md`.

## 1. Flow

```
 PCs (collectors/, shared/)  --HTTP-->  server/  -->  data/raw_events.db
                                                          |
             cyberia.pipeline run (night close, 00:30)    |    cyberia.behavior_agent.live (every minute, today)
                                                          v
 export/  ->  CERT r6.2 CSVs  ->  cyberia/preprocess (frozen)  ->  model.pt (frozen)  ->  cards.py (personal scale)
                                                                                         |
                                                   scored events (final + live)          v
                                                   cyberia/risk/engine.py  ------>  risk.db: scored_events, incidents,
                                                                                         risk_log, findings
                                                                                         |
                                                   cyberia/behavior_agent/behavior_score.py
                                                                                         v
                                                                       risk.db: ba_daily, ba_periods, ba_reports
                                                                                         |  one report per new or
                                                                                         |  changed suspicious period
                                                   decision_agent/agent.py               v
                                                                       decision.db: cases, decisions, audit_log, ...
                                                                       decisions/outbox/<case>-r<rev>.json
                                                                                         |
                                                   cyberia/dashboard (FastAPI + one-page UI)    Response Agent (to do)
```

The trigger is **event-driven**. After each risk-engine update (`service.py` live pass, and `pipeline.run` step 8
after the night replay), `behavior_score.update_and_decide()` recomputes the Behavior Agent score. Each new or
materially changed suspicious period writes a report, and `decision_agent.agent.process_pending()` handles each new
report once.

## 2. Components

| Component | Code | Writes | Decides with |
|---|---|---|---|
| Data Agent | `collectors/`, `shared/`, `server/`, `export/` | `data/raw_events.db`, CERT CSVs | nothing (collection only) |
| Preprocessing | `cyberia/preprocess/` | in memory | the training notebooks' code, frozen; protected by hashes (`tests/test_protected_artifacts.py`) |
| Fusion model | `output fusion lekhra/cyberia_behavior_model/` | `scores_<preprocessing>.db` | masked-event repair error = surprise; never retrained |
| Personal cards | `cyberia/cards.py` | `cards.json`, `personal_scores.csv`, `cards_in_force.npz` | each employee's own clean days in [d-60, d-14]; **no card, no score** |
| Risk engine | `cyberia/risk/` | `risk.db` | contribution = log rarity × reliability, linked events once, two clocks, triggers A/B/C, incident at 90 |
| LLM investigation | `cyberia/behavior_agent/investigate.py` | `risk.db` findings | explains only; code checks every claim |
| **Behavior Agent score** | `cyberia/behavior_agent/behavior_score.py` | `risk.db` ba_daily, ba_periods, ba_reports | CUSUM against own baseline, stages, sources; textbook constants |
| **Risk & Decision Agent** | `decision_agent/` | `decision.db`, `decisions/outbox/` | calibrated probability, business inputs of `config/decision.yaml` |
| **SOC dashboard** | `cyberia/dashboard/soc.py`, `static/index.html` | nothing (read-only) | displays; the old UI stays at `/classic` |

All stores are per dataset: `data/pipeline/<dataset>/` (`unified` = real + simulated employees in one population).

## 3. Behavior Agent score (behaviour over time)

The model sees single events, so a sudden anomaly. The Behavior Agent score looks at the same evidence over days,
using only evidence scored with the employee's **own** card.

1. **Daily evidence** e(u, d) = Σ contribution × reliability of the day's red events (same units as the risk engine).
2. **Drift**: a one-sided CUSUM against the employee's own baseline (active days in [d-60, d-14], the cards' window and
   quarantine). The reference value is k = 0.5 sd and the alarm line is h = 4 sd. The sd is never below the population
   sd, so one stray event of a quiet person is not a change. Once the drift reaches the line it is held there. The flag
   stays on while every day is above the baseline, and the period closes at most h/k = 8 quiet days after the
   behaviour stops.
3. **Suspicious period**: an excursion of the drift that reaches the line, from the change point (the last day the
   drift was 0) to the day it comes back to 0.
4. **Components** of the period up to day d:
   - duration;
   - drift;
   - stages reached in time order: access → preparation → collection → exfiltration. Exfiltration means data leaves the
     company: a copy to USB, a web upload, or mail to an outside address;
   - sources with evidence.
5. **Score 0–100**: each component's empirical tail among the reference days [d-60, d-14] of every employee, combined
   by Fisher's method, then given as a percentile among the reference days. It is not a probability.
6. **Model score** on the same scale: the day's strongest single red event as a percentile. The model flag is the risk
   policy's condition A.

Everything is causal: day d sees only days ≤ d (tested). Stages are read from facts on events the model already
flagged; they never create evidence.

The comparison on simulated attacks is in `reports/behavior/SCORE_COMPARISON.md`
(`python -m cyberia.behavior_agent.score_compare`).

## 4. Risk & Decision Agent

| Step | Module | Rule |
|---|---|---|
| 1 intake | `agent.py` | one case per employee and suspicious period (`CASE-<user>-<start>`); a new report means a new revision; overlapping risk-engine incidents are linked, not merged; a report whose period no longer exists is ignored |
| 2 context | `context.py` | role, privilege, data sensitivity (`config/employees_context.yaml`), past verdicts, resolved-incident notes, Phish360 (`data/context/phish360.csv`, latest test), sources not collected, usual computers; **missing = unknown**, counted as the highest level |
| 3 hypothesis | `hypothesis.py` | code, first match wins: insufficient data → phishing victim (failed Phish360 + access) → compromised account (starts with access on an unusual PC) → insider (data left) → legitimate change |
| 4 risk | `calibration.py`, `risk.py` | p = ridge logistic on labelled periods (leave-one-out; one label per period, the analyst's wins over the simulation's); impact = sensitivity impact × privilege multiplier; urgency = p × impact × recency (half-life of the risk engine's short clock) × stage progress; risk = p × impact + urgency |
| 5 action | `action.py` | argmin of cost + (1 − p) × disruption if benign + residual risk × risk, among the actions that fit today's free analyst minutes; unknown p or inputs → a human (notify analyst, else ticket), never monitor; strong containment is always `pending_approval` (enforced in code) |
| 6 explanation | not built | the `explanation` field is null; an LLM text with a fact validator comes next |
| 7 output | `agent.py`, `store.py` | decision JSON (`cyberia.decision/v1`) to the outbox, `decision.db`, one audit line per step, SHA-256 hash-chained (`verify_audit`) |
| 8 feedback | `agent.record_feedback()` | stores the verdict and an analyst label that the calibration uses next time; no dashboard form yet |

**Numbers.** There are no score thresholds anywhere. The only numbers are the business inputs in
`config/decision.yaml`, and they are all "to fill". While `demo_placeholders_allowed: true`, the developer
placeholders of `config/decision.demo.yaml` are used and every decision carries `config_status: demo placeholders`. In
production, set it to false: missing inputs then send every case to a human.

**Calibration start**: `python -m decision_agent.calibration --bootstrap-simulation` labels the simulated employees'
periods (threat if a period overlaps an attack episode). Analyst verdicts replace these labels as they arrive.

## 5. SOC dashboard

`python -m cyberia.dashboard` or `service.py` serves `http://127.0.0.1:8050`.

| Page | Shows | API |
|---|---|---|
| Overview | employees ranked by decision risk (then Behavior Agent score), open suspicious periods, red events per day by source, employees flagged per day by each score | `/api/soc/overview` |
| Employee | one time axis: Behavior Agent score (line), model score (daily peak), flag rows, the 5 source lanes (grey = ordinary, colour = red), the suspicious period band, optional ground truth; stages stepper; the decision of the period shown; evidence cards (responsible feature, observed vs expected) | `/api/soc/user/{u}?truth=` |
| Model vs Behavior | agreement tiles, per-employee flag strips, table | `/api/soc/compare` |
| Decisions | case queue, then each case's steps 1–5, cost bars, revisions, audit log with chain check | `/api/soc/cases`, `/api/soc/case/{id}` |
| Classic | the previous UI: live feed, incident pages, LLM findings, Excel export | `/classic` |

Design system: one stylesheet with tokens; light, dark and OS themes. Colour carries meaning only:
- the 5 sources: fixed order, validated for colour-vision deficiency, always labelled;
- the two scores: violet = Behavior Agent, brown = model;
- action level: monitor good, ticket/notify warning, reversible serious, strong critical, always with an icon and a
  label.

Every view has loading, empty and error states. Screenshots are in `reports/dashboard_screenshots/`.

## 6. Tests

`python -m pytest tests -q`. The new parts are covered by:
- `test_behavior_score.py`: stages, ordered chain, own-card rule, CUSUM period opens and closes, noise, causality,
  reports;
- `test_decision_agent.py`: config status, context unknowns, hypothesis order, calibration, risk formula, action and
  capacity, end to end (one case per period, revisions, stale reports, audit chain, outbox, feedback, approval);
- `test_soc_dashboard.py`: observed vs expected, and the API on local pipeline results (skipped without them).

## 7. Known limits

- 8 simulated attack episodes: too few for rates. The Behavior Agent score finds 4/8 and the model 3/8; the risk
  engine on its default policy finds 8/8 but with more false flags.
- The probability mapping is not informative yet (leave-one-out AUC 0.1 on 9 periods). It waits for analyst verdicts.
- The action ignores the hypothesis and the age of a closed period. Only p, impact, urgency and costs count, so a
  "legitimate change" can still get containment when p × impact is high.
- When SOC capacity is used up, the remaining cases can only get actions that take no analyst time (monitor). The
  decision says which action it would have been.
- Steps 6 and 8 (explanation validator, feedback form) and the Response Agent are not built.
