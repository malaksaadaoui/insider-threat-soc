# CYBERIA – controlled comparison A / B / C (2026-12-03)

Source data: `results.json`, `summary.csv`, `pooled_event_risk.json` in this folder (produced by
`python -m cyberia.experiments.compare --seeds 1-10`, runtime 1052 s). Synthetic results do not prove real-world detection performance.

## Design
| | |
|---|---|
| A | LLM generator data (`data/pipeline/synthetic`, 2 days, 665 tokens), labels = scenario origin only, original model |
| B | corrected simulator + original model (module error scale for the unknown employee, original thresholds) |
| C | corrected simulator + original model + personal error scale (notebook shrinkage formula, causal, alert days excluded, frozen during alert episodes) |
| Timelines | 10 seeds × (1 normal-only + 5 attacks × 2 timings) × 2 file profiles = 220 timelines of 80 days, USER@SARTHARION |
| Attacks | S1 leak, S2 job-search + USB theft, S3 keylogger, S4e e-mail exfiltration, S5 cloud upload (CERT r6.2 answer files as templates) |
| Timing | early = day 8 (inside the 30-day history window), late = day 42 |
| File profile | cert = CERT path/extension shapes; windows = nested live-like paths (outside the file vocabulary) |
| Ground truth | action: positives = `malicious`, `attack_context` excluded; cert: positives = `malicious` + `attack_context` (CERT answer-file convention) |
| Scoring | day by day exactly like production (`score_new`), verified identical by test |

Class imbalance (cert profile, late, pooled event tokens): 31,387 tokens, 693 malicious (base rate 2.2 %); with attack context 1,675 of 32,369 (5.2 %).
PR-AUC must be compared with these base rates (a random score has PR-AUC = base rate).

## 1. Normal vs attack score separation (B, cert profile, late)
Surprise quantiles q10 / q50 / q90 / q99:

| role | tokens | q10 | q50 | q90 | q99 | alert rate |
|---|---|---|---|---|---|---|
| normal | 30,694 | 0.70 | 1.93 | 3.61 | 6.09 | 6.2 % |
| attack_context | 982 | 0.57 | 1.57 | 3.03 | 5.02 | 3.1 % |
| malicious | 693 | 0.89 | 1.64 | 3.99 | 6.31 | 8.2 % |

Per module (ROC-AUC on surprise, recall at the model alert):

| module | ROC action | recall action | ROC cert | recall cert | FPR |
|---|---|---|---|---|---|
| http | **0.90** | 0.34 | 0.49 | 0.12 | 5.4 % |
| authentication | (no malicious logons) | – | **0.90** | 0.20 | 8.5 % |
| email | 0.49 | 0.14 | 0.50 | 0.15 | 5.7 % |
| file | 0.42 | 0.003 | 0.51 | 0.004 | 2.2 % |
| device | (connects are context) | – | 0.48 | 0.008 | 8.9 % |
| volume (day level) | 0.73 | 0.34 | 0.66 | 0.26 | 12.4 % (days) |

Per scenario (B, late, action convention; detected = at least one alert on a malicious action / on any attack token):

| scenario | ROC | PR-AUC (base) | recall | detected action / cert | median delay (h, alert available at day close) |
|---|---|---|---|---|---|
| S5 cloud upload | 0.97 | 0.035 (0.0016) | 0.90 | 9/10 / 9/10 | 13.5 |
| S1 leak | 0.89 | 0.017 (0.0037) | 0.00 | 0/10 / 7/10 | 24.7 |
| S3 keylogger | 0.60 | 0.040 (0.0097) | 0.27 | 10/10 / 10/10 | 16.1 |
| S4e e-mail exfiltration | 0.53 | 0.043 (0.0385) | 0.10 | 8/10 / 8/10 | 8.5 |
| S2 job search + USB theft | **0.35** | 0.039 (0.054) | 0.02 | 5/10 / 9/10 | 352 |

Pooled over all event modules (B): action ROC 0.47 on surprise / 0.41 on event_risk, PR-AUC 0.022 vs base 0.022;
cert ROC 0.43, PR-AUC 0.044 vs base 0.052. Early attacks: action ROC 0.49, PR-AUC 0.024 vs 0.022.

Windows file profile: pooled ROC looks higher (0.71–0.76) but this is a composition artefact: every out-of-vocabulary file
event gets surprise ≈ 3.9 whatever its role, and attack tokens are 31–38 % file events against < 2 % of normal tokens.
Inside the file module the windows profile ranks attacks worse (action ROC 0.36 vs 0.42). Per-module numbers are the valid view.

## 2. False positives (B)
| | cert profile | windows profile |
|---|---|---|
| FPR, normal-only timelines | 6.25 % of normal tokens | 6.26 % |
| FPR, first 30 days / afterwards | 7.8 % / 5.3 % | 8.2 % / 5.4 % |
| false alerts per employee-day (median of runs) | 0.69 (cold start 0.73, after 30 days 0.56) | 0.66 |
| false alert episodes per 80-day run (median) | 15.5, 2.6 alerts each | 17.5 |
| provisional alerts per run (median) | 5 of 37.5 | 6 of 37.5 |
| FPR of firm (non-provisional) alerts | 5.3 % | 5.2 % |
The CERT calibration targets 0.1 % per module; for this unknown employee the measured rate is ~60× higher. Main sources:
authentication 8.5 % (break pattern Logoff + Logon flagged on `logon_while_open`), device 8.9 %, volume days 12.4 %.

## 3. Recall and detection (B)
Recall at the model alert: action 8.2 % (late) / 8.7 % (early); cert 5.2 % / 6.9 %. Precision 2.9 % / 4.4 % ≈ base rate.
Attacks with ≥ 1 alert on a malicious action: 32/50 late, 35/50 early; on any attack token: 43/50, 49/50.

## 4. Personal baseline (C vs B, cert profile, late unless stated)
| metric | B | C |
|---|---|---|
| FPR all / after 30 days | 6.2 % / 5.3 % | **5.0 % / 3.5 %** |
| false alerts per day (normal-only, median) | 0.69 | **0.53** |
| ROC action (surprise / event_risk) | 0.47 / 0.41 | 0.57 / 0.50 |
| PR-AUC action (base 0.022) | 0.022 | 0.027 |
| PR-AUC cert (base 0.052) | 0.044 | 0.055 |
| recall action / cert | 8.2 % / 5.2 % | **7.1 % / 4.5 %** |
| attacks detected action / cert | 32/50 / 43/50 | **29/50 / 40/50** |
| S5 cloud upload detected | 9/10 | **5/10** |
| S3 keylogger median delay | 16 h | **37 h** |
| attack tokens absorbed into the baseline | – | 16 % (88 malicious tokens) |
| days usable for the baseline | – | 27 % (48 % excluded for alerts, 25 % frozen) |
Windows profile: no ranking gain (cert ROC on event_risk 0.68 → 0.69, PR-AUC on surprise 0.117 → 0.098).

## 5. A vs B
A (old LLM data, scenario-origin labels, 64 % "attack" tokens): FPR 28 %, 34 false alerts per day, ROC 0.44, PR-AUC 0.58
vs base 0.64. B: FPR 6.2 %, 0.69 false alerts per day. A and B are not comparable for detection (2 days, scenario labels,
unrealistic base rate); the drop in false alerts reflects the removal of the generator artefacts (overlapping scenarios).
