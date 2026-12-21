# CYBERIA - Insider Threat Detection

CYBERIA watches what employees do on their computers and finds behaviour that is unusual **for that person**.

```
Data Agent  ->  Preprocessing  ->  Fusion Model (model.pt)  ->  Behavior Agent  ->  Risk & Decision Agent
 collects        same as the        how unexpected is           personal cards,      decides what to do
 events          training           each event?                 risk score 0-100,    with a case: context,
                 notebooks                                      behaviour score,     hypothesis, risk,
                                                                LLM investigation,   action (pending
                                                                dashboard            approval if strong)
```

Rules for the whole system:
* The model decides what is unusual. There are no written rules ("USB at night = bad").
* The LLM explains and investigates. It never scores, never decides, and never sees ground truth.
* An employee with no personal card yet is **not scored**.

---

## 1. Data Agent (collect the events)

Small Python agents run on each Windows PC and collect 5 kinds of activity:

| Source | What | Where it comes from |
|---|---|---|
| logon | log on / log off | Windows Security events 4624, 4634, 4647 |
| device | USB connect / disconnect | WMI |
| file | files copied to / from USB | Sysmon event 11 or Security 4663 |
| email | sent mails | mail collector (`collectors/email_agent.py`) |
| http | web requests | `collectors/http_agent.py` |

Events are saved first in a local spool (SQLite), so nothing is lost when the network is down. They are then sent to a
server that stores them in `data/raw_events.db`. The exporter writes CSV files in the **CERT r6.2 format**, which is
the format the model was trained on.

Setup:
```powershell
pip install -r requirements.txt

# server (any computer)
uvicorn server.app:app --host 0.0.0.0 --port 8000          # test: http://localhost:8000/health

# each monitored PC (as Administrator)
PowerShell -ExecutionPolicy Bypass -File scripts\install_sysmon.ps1
PowerShell -ExecutionPolicy Bypass -File scripts\setup_audit_fr.ps1
Copy-Item config.example.json config.json                  # set server_url and token
PowerShell -ExecutionPolicy Bypass -File scripts\test_collection.ps1
python -m shared.run_agents --config config.json

# export to CERT CSVs
python auto_export.py --interval 30
```

Code: `collectors/`, `shared/`, `server/`, `export/`.

Simulated employees, used for testing, are written to the same database as the real ones:
* `agent/`: an LLM scenario generator (employee SYNTH01).
* `cyberia/simulate/`: a population of employees with normal days, normal changes (travel, new software) and attacks.
  Example: `python -m cyberia.simulate.add_employees --set v3` adds OMAR and MALEK (insiders) and RAMI (honest), over 150 days.

Labels (which events are attacks) are kept outside the model input. Only the evaluation scripts read them.

---

## 2. Preprocessing

`cyberia/preprocess/` turns the CSVs into model input **exactly like the training notebooks did**. The notebooks and
their saved settings are in `notebooks_preprocessing/`, one folder per module:

| Folder | Content |
|---|---|
| `logon/` | logon notebook, feature spec, logon / logoff profiles |
| `device/` | device sequences notebook, `sequences.json` |
| `file/` | `preprocessor.py`, `features.py`, `encoding.py`, `preprocessing_config.json` |
| `mail/` | email notebooks, feature spec, config |
| `http/` | http notebook |
| `fusion/` | fusion notebook (builds the event sequences), users notebook |
| `multimodal/` | early / late fusion notebook (phish360) |

These files are frozen. `tests/test_protected_artifacts.py` checks that they never change.

---

## 3. The Model

Folder: `output fusion lekhra/cyberia_behavior_model/` (`model.pt`, `config.json`, `scales.npz`, `inference.py`).

* Each event becomes a token. The tokens of one employee are put in time order (logon, mail, device, file, web together).
* During training the model learned to **repair damaged events** from the events around them (up to 128 events).
  It was trained on CERT r6.2, 40 epochs.
* When the model repairs an event badly, the event is **unexpected**. This repair error is the `surprise`.
* `event_risk` = how rare that surprise is in its module (1.0 = the rarest). An event is **red** when it is rarer than
  the model's own limit.

```python
from inference import BehaviorScorer
scorer = BehaviorScorer("output fusion lekhra/cyberia_behavior_model")
scores = scorer.score(events_df)        # surprise, event_risk, alert, top_feature for each event
```

The model is never retrained. An optional monthly LoRA adapter (`cyberia/continual/`) can learn the company's normal
later. It is not used yet.

---

## 4. Behavior Agent

Always on, with one command:
```
python -m cyberia.behavior_agent.service            # agent + dashboard on http://127.0.0.1:8050
```

What it does:
1. **Live scoring** every minute: today's new events go through the model (`behavior_agent/live.py`).
2. **Night close** at 00:30: the final scores of yesterday replace the live ones. If the PC was off, the missed night is
   done at start.
3. **Personal cards** (`cyberia/cards.py`): each employee gets their own scale, built from their own clean days
   (between 60 and 14 days ago). What is normal for one person can be strange for another.
   **No card means no score.** A new employee waits until they have a card.
4. **Risk score 0-100** (`cyberia/risk/`): each red event raises the employee's score, **based on the events before
   it**:
   * Linked events (same file, same USB, same web or mail domain, close in time) count once.
   * A repeated habit counts less each time.
   * Ordinary events add nothing.
   * The score fades over time with two clocks: a fast one (halved every 12 hours) for quick attacks, and a slow one
     (halved every 7 days) for slow insiders.
   * **At 90 an incident opens.** It stays open until the administrator closes it.
5. **LLM investigation** (`behavior_agent/investigate.py`): when an incident opens or grows, the LLM reads the events
   and writes what happened. Code checks the answer. The LLM also explains single red events.
6. **Habits and missing data** (`behavior_agent/evolution.py`): the usual hours and sources of each person, and sources
   that stopped sending.
7. **Behavior Agent score** (`behavior_agent/behavior_score.py`): its own score per employee and per day, next to the
   model's event scores in `risk.db` (`ba_daily`, `ba_periods`). It looks at behaviour **over time**: how long, how far
   above the employee's own baseline (CUSUM drift), how many scenario stages in order (access → preparation →
   collection → exfiltration) and how many sources. A drift that reaches the alarm line opens a **suspicious period**;
   every new or changed period writes a **Behavior Agent report** (`ba_reports`), the trigger of the Decision Agent.
   Which simulated attacks each score finds, and how early: `reports/behavior/SCORE_COMPARISON.md`.
8. **SOC dashboard** (`cyberia/dashboard/`, http://127.0.0.1:8050):
   * Overview: employees ranked by risk, open suspicious periods, red events per day by source, flags per day.
   * Employee page: one timeline with both scores and the events of the 5 sources, the suspicious period, the scenario
     stages, the decision and evidence cards (the responsible feature, observed vs expected).
   * Model vs Behavior: where the two scores agree, and where only one flags.
   * Decisions: the Decision Agent's case queue and each case's steps, revisions and audit log.
   * Classic view (`/classic`): live feed, incident pages with the AI findings and the **Excel export**.

Data: `data/pipeline/unified/` (scores, `cards.json`, `risk.db`, live scores).

Results on the simulated employees: OMAR (slow night hoarding) reached 92-97, and MALEK reached 91 (keylogger) and
90-92 (fast exfiltration). The AI investigated both. Some honest employees also got false incidents, and EMP003
(keylogger) is missed. This is simulated data, so re-check it on real data.

---

## 5. Risk & Decision Agent (`decision_agent/`, steps 1-5 built)

Event-driven: each new Behavior Agent report is handled once (after every live pass and after the night close).
1. **Intake**: one case per employee and suspicious period; a new report on the same period is a new revision.
2. **Context**: role, privilege, data sensitivity (`config/employees_context.yaml`), past verdicts, Phish360 results
   (`data/context/phish360.csv`). Missing = **unknown, never safe** (counted as the highest level).
3. **Hypothesis**, decided by code: insider, compromised account, phishing victim, legitimate change, insufficient data.
4. **Risk** = calibrated probability × impact + urgency. The probability is fitted on labelled cases (analyst verdicts;
   simulation labels to start): no hand-written threshold.
5. **Action** = lowest expected cost (monitor, ticket, notify analyst, reversible containment, strong containment)
   within SOC capacity. Strong containment is always `pending_approval`.

Output: a decision JSON per revision (`data/pipeline/<dataset>/decisions/outbox/`, for the Response Agent), the dashboard
(`decision.db`) and a hash-chained audit log. Not built yet: 6 (LLM explanation + validator) and 8 (the dashboard
form for analyst verdicts; `record_feedback()` already stores them and the calibration uses them).

**The only numbers are business inputs** in `config/decision.yaml` (impact per data sensitivity, privilege multiplier,
action costs, SOC capacity). They are all **"to fill"**. Until they are filled, the demo values of
`config/decision.demo.yaml` are used and every decision says `demo placeholders`.

---

## Useful commands

```
python -m cyberia.pipeline run                      # full run: export, preprocessing, scores, cards, risk
python -m cyberia.pipeline evaluate                 # compare with the simulation labels
python -m cyberia.behavior_agent.service --once     # one pass, then stop
python -m cyberia.dashboard                         # dashboard only
python -m cyberia.risk.engine --rebuild             # rebuild risk.db from all scores
python -m cyberia.behavior_agent.behavior_score --decide   # Behavior Agent score + periods, then the Decision Agent
python -m cyberia.behavior_agent.score_compare      # model vs Behavior Agent on the simulated attacks (report)
python -m decision_agent.calibration --bootstrap-simulation   # label the simulated periods (calibration start)
python -m decision_agent.agent                      # handle new Behavior Agent reports (--rebuild: decide all again)
python -m cyberia.health                            # are all sources arriving?
python -m pytest tests -q
```

Secrets: `.env` (API keys) and `config.json` (token) are never committed (see `.gitignore`).
