# CYBERIA architecture

How the parts fit, where each one writes, and the rules each one keeps. For setup and commands, see `README.md`.

## 1. Flow

```
 PCs (data_agent/collectors/, shared/)  --HTTP-->  server/  -->  data/raw_events.db
                                                          |
             behavior_agent.pipeline run (night close, 00:30)    |    behavior_agent.live (every minute, today)
                                                          v
 export/  ->  CERT r6.2 CSVs  ->  behavior_agent/preprocess (frozen)  ->  model.pt (frozen)  ->  cards.py (personal scale)
                                                                                         |
                                                   scored events (final + live)          v
                                                   behavior_agent/risk/engine.py  ------>  risk.db: scored_events, incidents,
                                                                                         risk_log, findings
                                                                                         |
                                                   behavior_agent/behavior_score.py
                                                                                         v
                                                                       risk.db: ba_daily, ba_periods, ba_reports
                                                                                         |  one report per new or
                                                                                         |  changed suspicious period
                                                                                         v
                                                   Decision Agent (removed for now)   ->   Response Agent (to do)

                                                   behavior_agent/dashboard (FastAPI + one-page UI): reads risk.db, scores
```

The trigger is **event-driven**. After each risk-engine update (`service.py` live pass, and `pipeline.run` step 8
after the night replay), `behavior_score.update_safely()` recomputes the Behavior Agent score. Each new or materially
changed suspicious period writes a report (`ba_reports`), kept for a Decision Agent (removed on 2026-12-21, to be
redone; the first version is in git commit `f211fcd`).

## 2. Components

| Component | Code | Writes | Decides with |
|---|---|---|---|
| Data Agent | `data_agent/collectors/`, `shared/`, `server/`, `export/` | `data/raw_events.db`, CERT CSVs | nothing (collection only) |
| Preprocessing | `behavior_agent/preprocess/` | in memory | the training notebooks' code, frozen; protected by hashes (`tests/test_protected_artifacts.py`) |
| Fusion model | `model/` | `scores_<preprocessing>.db` | masked-event repair error = surprise; never retrained |
| Personal cards | `behavior_agent/cards.py` | `cards.json`, `personal_scores.csv`, `cards_in_force.npz` | each employee's own clean days in [d-60, d-14]; **no card, no score** |
| Risk engine | `behavior_agent/risk/` | `risk.db` | contribution = log rarity × reliability, linked events once, two clocks, triggers A/B/C, incident at 90 |
| LLM investigation | `behavior_agent/investigate.py` | `risk.db` findings | explains only; code checks every claim |
| **Behavior Agent score** | `behavior_agent/behavior_score.py` | `risk.db` ba_daily, ba_periods, ba_reports | CUSUM against own baseline, stages, sources; textbook constants |
| Decision Agent | removed for now | — | — |
| **SOC dashboard** | `behavior_agent/dashboard/soc.py`, `static/index.html` | nothing (read-only) | displays (the old `/classic` page was removed: its incident pages moved into this view) |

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
(`python -m behavior_agent.score_compare`).

## 4. Decision Agent (removed for now)

The first version (statistics, no LLM: fixed hypothesis checks, a probability fitted on labelled periods, the action
with the lowest expected cost) was removed on 2026-12-21, to be redone later. Code: git commit `f211fcd`
(`decision_agent/`, `config/decision*.yaml`, `tests/test_decision_agent.py`). Last data:
`data/backups/decision_agent_removed_2026-12-21/`. It plugs in on the Behavior Agent reports (`ba_reports`).

## 5. SOC dashboard

`python -m behavior_agent.dashboard` or `service.py` serves `http://127.0.0.1:8050`.

| Page | Shows | API |
|---|---|---|
| Overview | employees ranked by the Behavior Agent score (then the model score), open incidents and suspicious periods, red events per day by source, employees flagged per day by each score | `/api/soc/overview` |
| Employee | one time axis: Behavior Agent score (line), model score (daily peak), flag rows, the 5 source lanes (grey = ordinary, colour = red), the suspicious period band, optional ground truth; stages stepper; open incidents; evidence cards (responsible feature, observed vs expected) | `/api/soc/user/{u}?truth=` |
| Model vs Behavior | agreement tiles, per-employee flag strips, table | `/api/soc/compare` |
| Live activity | the events the Data Agent is collecting now, with their live score against the employee's limit, rarity, verdict and the AI's explanation of a red event; filters; refresh every 15 s | `/api/live`, `/api/event/{m}/{id}/explain` |
| Incidents | risk-engine incidents (open / closed / all); each incident: score, why it opened, AI findings (ask again), red events with the AI's explanation, Excel export, close form | `/api/incidents`, `/api/incident/{id}` (+ `/excel`, `/investigate`, `/resolve`), `/api/event/{m}/{id}/explain` |

Design system: one stylesheet with tokens; light, dark and OS themes. Colour carries meaning only:
- the 5 sources: fixed order, validated for colour-vision deficiency, always labelled;
- the two scores: violet = Behavior Agent, brown = model;
- risk score: green under 45, orange 45–89, red from 90 (an incident), always with the number.

Every view has loading, empty and error states. Screenshots are in `reports/dashboard_screenshots/`.

## 6. Tests

`python -m pytest tests -q`. The new parts are covered by:
- `test_behavior_score.py`: stages, ordered chain, own-card rule, CUSUM period opens and closes, noise, causality,
  reports;
- `test_soc_dashboard.py`: observed vs expected, and the API on local pipeline results (skipped without them).

## 7. Known limits

- 8 simulated attack episodes: too few for rates. The Behavior Agent score finds 4/8 and the model 3/8; the risk
  engine on its default policy finds 8/8 but with more false flags.
- The Decision Agent and the Response Agent are not built (the first Decision Agent was removed to be redone).
