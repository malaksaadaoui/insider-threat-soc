# CYBERIA pipeline

Data Agent → training-identical preprocessing → Fusion Model (`model.pt`, unchanged) → Behavior Agent → JSON reports.

```
python -m data_agent.export.auto_export --interval 30                           # ONE shared dataset -> data/cert, labels -> data/labels/labels.csv
python -m behavior_agent.pipeline run                                # unified dataset (collectors + generator), default
python -m behavior_agent.pipeline evaluate                           # labels of the generated employees only
python -m behavior_agent.pipeline run --path-adapter original       # without the file path adapter -> reports/unified_original/
python -m behavior_agent.pipeline run --dataset real                 # real Data Agent activity, scores closed days (<= yesterday)
python -m behavior_agent.pipeline run --dataset real --no-llm        # evidence only, no LLM call
python -m behavior_agent.pipeline run --dataset synthetic --through-day 2026-12-03   # LLM-generator data (scenario-origin labels)
python -m behavior_agent.simulate.build --seed 1 --attack S2_jobsearch_theft --attack-day 42 --out data/sim/demo
python -m behavior_agent.experiments.compare --seeds 1-10 --out reports/experiments/main   # A/B/C comparison
python -m pytest tests -q
```

| Stage | Code | Output |
|---|---|---|
| Export (real / synthetic kept apart) | `data_agent/export/to_cert_csv.py` (`dataset=`) | `data/pipeline/<dataset>/*.csv` |
| Preprocessing | `behavior_agent/preprocess/{authentication,email,device,file,http}.py`, `fusion.py` | event table in the model's input contract |
| Scoring | `behavior_agent/scoring.py` (package `inference.py` BehaviorScorer) | `data/pipeline/<dataset>/scores_<path preprocessing>.db` (each token once per version) |
| History reliability | `behavior_agent/history.py` | provisional alerts (missing history is not suspicion) |
| Behavior Agent | `behavior_agent/{evidence,llm,report}.py` | `reports/<dataset>/<USER>.json` |
| Evaluation simulator | `behavior_agent/simulate/` | `data/sim/<run>/{raw_events.db, cert/*.csv, truth/}` |
| Experiments | `behavior_agent/experiments/` | `reports/experiments/<name>/{results.json, summary.csv}` |

Frozen artifacts (never refitted, hash-checked by `tests/test_protected_artifacts.py`): the model package in
`model/` and the preprocessing artifacts in `notebooks/`.
Organisation setting: `behavior_agent/artifacts.py: INTERNAL_DOMAIN = "company.com"`.

## New employees (cold start)
Every event is scored from the first day; there is no waiting period and no minimum number of events (the model is
bidirectional and reads windows of up to 128 events). `behavior_agent/history.py` classifies each model input as *immediate*,
*short* (compares with the employee's own previous events / first-time novelty) or *long* (the model's own 30-day window:
`n_prev30d_log1p`, volume `*_vs30d`). An alert is **provisional** when its most unexpected input needs history the employee
does not have yet (< 30 days). Reports state this as missing history, never as evidence.

## Known input gaps of the frozen preprocessing (reported, not changed)
* File: the notebook path parser only understands `X:\file` and `X:\DIR\file` (CERT r6.2 paths are never deeper). A nested
  Windows path gets path shape OTHER **and** extension `<none>` (even `.txt`/`.pdf`), and modern extensions (docx, xlsx, ...)
  are outside the 6-extension vocabulary. Reports flag such events (`extension_in_training_vocabulary`,
  `path_shape_in_training_vocabulary`).
  Fix, used by the pipeline by default (`pipeline.DEFAULT_PATH_ADAPTER = "path_adapter_v3"`, no option needed): only the
  filename given to the unchanged preprocessing is rewritten into a CERT-shaped, one-to-one, readable surrogate
  (`behavior_agent/preprocess/path_adapter.py`; results in `reports/experiments/path_adapter_v1/REPORT.md` and
  `.../path_adapter_v3/REPORT.md`). v3 = v1 + Windows path normalisation, network shares, more extensions mapped by file
  format, and `file_category` / `folder_category` / `original_ext` in reports. Reports keep the real path (`file`) and
  show the surrogate (`model_input_path`). It removes false file alerts caused by unreadable paths; it does not improve
  file-attack detection. `--path-adapter path_adapter_v1` or `--path-adapter original` (no adapter) run the other versions,
  each with its own score store and `reports/<dataset>_<version>/`. `fusion.build_all` itself still defaults to the original (notebook-equivalence tests).
* The 30-day features are biased low/high during an employee's first 30 days (see history.py).

## One shared dataset (default)
Data Agent collectors and the LLM generator write to the same `raw_events.db`; `export(..., dataset="unified")` writes
ONE set of CERT CSVs (one model input, many employees per file as in CERT). Employees: `USER@SARTHARION` (real
collectors only), `SYNTH01@PC-SYNTH01` (dynamic LLM scenario agent, `agentic_config.synthetic_user/synthetic_pc`),
`EMP001..EMP004` (population agent). The dynamic agent refuses to start with the account or PC watched by the
collectors (`data_agent/synthetic/identity.py`: this PC's name, the account the agent runs under, the user map,
`agentic_config.reserved_users`). It also binds the LLM's free text to SYNTH01 (profile folder, sender / recipient
mailbox) and drops any scenario whose events still name a monitored account. Older LLM rows already stored as
USER@SARTHARION are moved to the same `SYNTH01@PC-SYNTH01` at export, also inside profile paths and e-mail local parts
(`--synthetic-user/--synthetic-pc` in `data_agent.export.to_cert_csv`), so they never enter a monitored employee's timeline. Their labels are written
outside the CSV folder (`data/labels/labels.csv`, `data/pipeline/labels/unified_labels.csv`) and are read only by
`evaluate`. Reports carry `employee_origin` (monitored / generated). `--mode separate` / `--dataset real|synthetic` keep
the previous two-folder behaviour. Device `file_tree` is matched per PC and drive.

## Simulated employee population (continuous)
`behavior_agent/simulate/population.py`, run as the `population` agent (`data_agent/synthetic/population_agent.py`, `population_config` in
config.json): 4 employees (EMP001@PC-EMP001 ... EMP004@PC-EMP004), generated day by day for all employees together,
starting `history_days` before today and then in real time. Each has a drifting daily routine and 3–4 scenarios spread
over `period_days` (benign episodes B1–B5; one CERT-based attack for each of the `insiders`). Events go through the spool
like the collectors'; labels travel in the payload and end up only in the labels file. State: `data/population_state.pkl`
(delete it to start a new population). Preview the plan: `python -m behavior_agent.simulate.population`.
Generated events keep their own identity in the shared dataset; only generated events that reuse a real employee/PC
(older LLM-generator rows recorded as USER@SARTHARION) are moved to SYNTH01@PC-SYNTH01.

## Synthetic data
* `data_agent/synthetic/` (LLM generator): scenario-origin labels only; scenarios are now sequential (no overlap, `data/agentic_state.json`).
* `behavior_agent/simulate/` (evaluation): reproducible one-employee timelines from CERT reference statistics, attacks injected after
  a normal period, action-level ground truth (`normal`, `attack_context`, `malicious`) kept outside the model input.

Report sections are labelled `observed` (logs), `model` (Fusion Model outputs), `derived` (agent statistics on the employee's
own history), `interpretation` (LLM, validated by code: only existing event refs, numbers present in the evidence, catalogue
scenarios, no fixed working-hour judgements, no claims about the model's internal reasoning). The LLM never scores events.
