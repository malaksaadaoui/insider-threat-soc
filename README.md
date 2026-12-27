# CYBERIA - Insider Threat Detection

**Presentation:** [docs/DEMO.md](docs/DEMO.md) (one command builds a 20-employee company and runs the whole chain).

CYBERIA watches what employees do on their computers and finds behaviour that is unusual **for that person**.

```
Data Agent  ->  Preprocessing  ->  Fusion Model (model.pt)  ->  Behavior Agent  ->  (Decision Agent: removed for now)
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

## Project layout

```
insider_agent/
├── data_agent/            Agent 1: collects activity, stores it, exports CERT CSVs
│   ├── collectors/        logon, device, file, email, http collectors
│   ├── common/            config, event envelope, spool, shipper, Windows log parsers
│   ├── server/            ingest API (FastAPI) -> data/raw_events.db
│   ├── export/            to_cert_csv.py, auto_export.py
│   ├── synthetic/         LLM scenario generator (simulated employee SYNTH01)
│   └── run_agents.py      starts the enabled collectors + shipper
├── behavior_agent/        Agent 2: scores and investigates
│   ├── pipeline.py        daily run: export -> preprocess -> score -> cards -> ranking -> risk -> behaviour score
│   ├── service.py         always-on agent (live scoring, night close, LLM investigations)
│   ├── preprocess/        training-identical preprocessing
│   ├── risk/              risk score 0-100 and incidents
│   ├── dashboard/         SOC dashboard
│   ├── simulate/          simulated employee population (tests)
│   └── experiments/  continual/  continual_demo/
├── decision_agent/        Agent 3: the AI recommends priority + actions for each suspicious case; you approve (docs/DECISION_AGENT.md)
├── response_agent/        Agent 4: runs approved actions only, with an audit log (containment = dry-run for now)
├── model/                 frozen Fusion Model (model.pt, scales.npz, config.json, inference.py)
│   └── training_outputs/  the training notebook's outputs (not used by the code)
├── notebooks/             training notebooks and their saved settings, one folder per module (frozen)
├── config/                config.json (token, agents) and examples
├── docs/                  ARCHITECTURE, HOW_IT_WORKS, EMAIL_COLLECTION, BEHAVIOR_AGENT_NOTES
├── scripts/               Windows setup scripts, Sysmon, start_mailpit.bat, daily_run.ps1
├── tests/
├── data/                  collected events, scores, risk.db (not committed)
└── reports/               pipeline and experiment reports
```

## Running it (one terminal each, from the project folder)

```powershell
uv sync                                                    # once, or after pyproject.toml changes

# 1. ingest server
$env:INGEST_TOKEN = "test-token-change-this-in-production"
$env:RAW_DB = "data/raw_events.db"
uv run python -m uvicorn data_agent.server.app:app --host localhost --port 8000

# 2. Data Agent collectors (as Administrator)
uv run python -m data_agent.run_agents --config config/config.json

# 3. export to CERT CSVs every 30 s
uv run python -m data_agent.export.auto_export --interval 30

# 4. Mailpit (email collection)
.\scripts\start_mailpit.bat

# 5. Behavior Agent + dashboard (http://127.0.0.1:8050)
uv run python -m behavior_agent.service            # add --demo for the Lab
```

---

## 1. Data Agent (collect the events)

Small Python agents run on each Windows PC and collect 5 kinds of activity:

| Source | What | Where it comes from |
|---|---|---|
| logon | log on / log off | Windows Security events 4624, 4634, 4647 |
| device | USB connect / disconnect | WMI |
| file | files copied to / from USB | Sysmon event 11 or Security 4663 |
| email | sent mails | mail collector (`data_agent/collectors/email_agent.py`) |
| http | web requests | `data_agent/collectors/http_agent.py` |

Events are saved first in a local spool (SQLite), so nothing is lost when the network is down. They are then sent to a
server that stores them in `data/raw_events.db`. The exporter writes CSV files in the **CERT r6.2 format**, which is
the format the model was trained on.

Setup:
```powershell
uv sync                                                    # creates .venv from pyproject.toml / uv.lock

# server (any computer)
uv run python -m uvicorn data_agent.server.app:app --host 0.0.0.0 --port 8000   # test: http://localhost:8000/health

# each monitored PC (as Administrator)
PowerShell -ExecutionPolicy Bypass -File scripts\install_sysmon.ps1
PowerShell -ExecutionPolicy Bypass -File scripts\setup_audit_fr.ps1
Copy-Item config\config.example.json config\config.json                  # set server_url and token
PowerShell -ExecutionPolicy Bypass -File scripts\test_collection.ps1
uv run python -m data_agent.run_agents --config config/config.json

# export to CERT CSVs
uv run python -m data_agent.export.auto_export --interval 30
```

Code: `data_agent/` (`collectors/`, `common/`, `server/`, `export/`).

Simulated employees, used for testing, are written to the same database as the real ones:
* `data_agent/synthetic/`: an LLM scenario generator (employee SYNTH01).
* `behavior_agent/simulate/`: a population of employees with normal days, normal changes (travel, new software) and attacks.
  Example: `python -m behavior_agent.simulate.add_employees --set v3` adds OMAR and MALEK (insiders) and RAMI (honest), over 150 days.

Labels (which events are attacks) are kept outside the model input. Only the evaluation scripts read them.

---

## 2. Preprocessing

`behavior_agent/preprocess/` turns the CSVs into model input **exactly like the training notebooks did**. The notebooks and
their saved settings are in `notebooks/`, one folder per module:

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

Folder: `model/` (`model.pt`, `config.json`, `scales.npz`, `inference.py`).

* Each event becomes a token. The tokens of one employee are put in time order (logon, mail, device, file, web together).
* During training the model learned to **repair damaged events** from the events around them (up to 128 events).
  It was trained on CERT r6.2, 40 epochs.
* When the model repairs an event badly, the event is **unexpected**. This repair error is the `surprise`.
* `event_risk` = how rare that surprise is in its module (1.0 = the rarest). An event is **red** when it is rarer than
  the model's own limit.

```python
from inference import BehaviorScorer
scorer = BehaviorScorer("model")
scores = scorer.score(events_df)        # surprise, event_risk, alert, top_feature for each event
```

The model is never retrained. An optional monthly LoRA adapter (`behavior_agent/continual/`) can learn the company's normal
later. It is not used yet.

---

## 4. Behavior Agent

Always on, with one command:
```
uv run python -m behavior_agent.service            # agent + dashboard on http://127.0.0.1:8050
```

What it does:
1. **Live scoring** every minute: today's new events go through the model (`behavior_agent/live.py`).
2. **Night close** at 00:30: the final scores of yesterday replace the live ones. If the PC was off, the missed night is
   done at start.
3. **Personal cards** (`behavior_agent/cards.py`): each employee gets their own scale, built from their own clean days
   (between 60 and 14 days ago). What is normal for one person can be strange for another.
   **No card means no score.** A new employee waits until they have a card.
4. **Risk score 0-100** (`behavior_agent/risk/`): each red event raises the employee's score, **based on the events before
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
   every new or changed period writes a **Behavior Agent report** (`ba_reports`), kept for a future Decision Agent.
   Which simulated attacks each score finds, and how early: `reports/behavior/SCORE_COMPARISON.md`.
8. **SOC dashboard** (`behavior_agent/dashboard/`, http://127.0.0.1:8050): one list, one number, one label, one decision.
   * **Cases** (home): one case per employee with something open (their incidents + their suspicious period).
     **Risk** = the risk engine's score now (the only number). **Label**: `Sustained pattern` when the Behavior Agent
     confirms a lasting pattern (look first), `Short burst` when only the risk engine flags (review after: mostly
     ordinary activity, but short attacks look like this too). Employees learning (no personal card yet) or without
     recent data are listed apart, never as "normal".
   * **Case page**: what the AI found (automatic, "Re-run" to ask again), the attack stages, a timeline (risk per day,
     the sustained pattern, the 5 sources), the most telling evidence with observed vs expected and "Explain", habits
     and data, the Excel export, and **Close case** with a verdict: Threat confirmed / Benign - explained /
     False positive / Keep watching (stored with the note and who closed it: the labels for later calibration).
   * **Data**: collection per employee and source, machines' heartbeats, live scoring, and the live feed.
   * **Lab** (only with `--demo`): the three scores side by side, the simulation ground truth.
   * **Sign-in:** every page needs an account (`uv run python -m behavior_agent.dashboard.users add <name>`; salted
     PBKDF2 hashes in `config/dashboard_users.json`, never committed). Sessions last 8 hours; 5 wrong passwords lock
     sign-in for 5 minutes; decisions record the signed-in name.
   * Trigger D: an open suspicious period opens an incident (or confirms the open one), so every sustained pattern is a
     case. Every action that changes something needs the dashboard's token (`CYBERIA_DASHBOARD_TOKEN` in `.env`, or a
     random one per start); `CYBERIA_ANALYST` in `.env` names who closes cases.

Data: `data/pipeline/unified/` (scores, `cards.json`, `risk.db`, live scores).

Results on the simulated employees: OMAR (slow night hoarding) reached 92-97, and MALEK reached 91 (keylogger) and
90-92 (fast exfiltration). The AI investigated both. Some honest employees also got false incidents, and EMP003
(keylogger) is missed. This is simulated data, so re-check it on real data.

---

## 5. Decision Agent and Response Agent

See [docs/DECISION_AGENT.md](docs/DECISION_AGENT.md): for each suspicious case the LLM recommends a priority and actions,
Python validates them (fixed action catalog, targets from the case, protected partners), you approve or reject on the
case page, and the Response Agent runs approved actions only (containment is dry-run in this version).

### Earlier attempt (removed 2026-12-21)

A first Decision Agent (statistics, no LLM) was built and then **removed on 2026-12-21**, to be redone later. It is in
the git history (commit `f211fcd`, folder `decision_agent/` and `config/decision*.yaml`), and its last data is in
`data/backups/decision_agent_removed_2026-12-21/`. The Behavior Agent still writes one report per new or changed
suspicious period (`ba_reports` in `risk.db`): that is where a new Decision Agent plugs in.

---

## Useful commands

```
uv run python -m behavior_agent.pipeline run                      # full run: export, preprocessing, scores, cards, risk
uv run python -m behavior_agent.pipeline evaluate                 # compare with the simulation labels
uv run python -m behavior_agent.service --once     # one pass, then stop
uv run python -m behavior_agent.dashboard                         # dashboard only
uv run python -m behavior_agent.risk.engine --rebuild             # rebuild risk.db from all scores
uv run python -m behavior_agent.behavior_score    # Behavior Agent score + suspicious periods + reports
uv run python -m behavior_agent.score_compare      # model vs Behavior Agent on the simulated attacks (report)
uv run python -m behavior_agent.health                            # are all sources arriving?
uv run python -m decision_agent                    # AI recommendations for suspicious cases whose facts changed
uv run python -m pytest tests -q
```

Secrets: `.env` (API keys) and `config/config.json` (token) are never committed (see `.gitignore`).
