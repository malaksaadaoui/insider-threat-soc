# Model score vs Behavior Agent score on the simulated attacks

Generated 2026-12-14T16:33:21 by `python -m cyberia.behavior_agent.score_compare` on dataset `unified` (10 simulated employees, 7 of them insiders, 733 scored employee-days, scores through 2026-12-11).

**Read this first.** The data are the repository's own simulated employees (`cyberia/simulate/add_employees.py`, sets v1, v2, v3), scored by the real frozen model (`model.pt`) through the real pipeline. The ground truth is the simulator's labels, read only by this report. Nothing was tuned on these labels: the Behavior Agent score uses textbook CUSUM constants and the cards' window, and the model flag is the risk policy's existing condition A. It is still a small simulated population (8 attack episodes): treat the numbers as a first check, not as performance on real employees.

## What is compared

| Score | What it measures | Flag |
|---|---|---|
| Model score | the day's strongest single red event (sudden anomaly), as a percentile of the reference days | condition A of the risk policy: one very rare, reliable event |
| Behavior Agent score | behaviour over time: duration, cumulative drift (CUSUM vs own baseline), scenario stages in order, sources (Fisher-combined, percentile of the reference days) | CUSUM alarm: drift >= 4 sd of the employee's baseline |
| Risk engine (reference) | existing two-clock risk score 0-100 | score >= 90 (an incident condition) |

## Which attacks each score detects, and how early

Detected = a flag on a day inside the episode (from its first to its last labelled day). `day +N` = N days after the episode started.

| Employee | Scenario | Episode | Model score | Behavior Agent score | Risk engine |
|---|---|---|---|---|---|
| EMP006 | S1_leak | 2026-12-03 → 2026-12-07 (5 d) | missed | missed | day +0 (2026-12-03, 4 d before end) |
| EMP007 | S2_jobsearch_theft | 2026-11-04 → 2026-12-01 (28 d) | day +26 (2026-11-30, 1 d before end) | missed | day +26 (2026-11-30, 1 d before end) |
| EMP008 | S4e_email_exfiltration | 2026-11-02 → 2026-11-30 (29 d) | missed | missed | day +0 (2026-11-02, 28 d before end) |
| EMP009 | L1_slow_jobsearch | 2026-10-15 → 2026-11-25 (42 d) | day +14 (2026-10-29, 27 d before end) | day +14 (2026-10-29, 27 d before end) | day +1 (2026-10-16, 40 d before end) |
| EMP010 | L2_slow_hoarding | 2026-10-20 → 2026-11-27 (39 d) | day +24 (2026-11-13, 14 d before end) | day +24 (2026-11-13, 14 d before end) | day +0 (2026-10-20, 38 d before end) |
| MALEK | S3_keylogger | 2026-10-26 → 2026-10-28 (3 d) | missed | missed | day +0 (2026-10-26, 2 d before end) |
| MALEK | L4_exfiltration_burst | 2026-11-19 → 2026-11-25 (7 d) | missed | day +6 (2026-11-25, 0 d before end) | day +0 (2026-11-19, 6 d before end) |
| OMAR | L3_night_hoarding | 2026-10-26 → 2026-11-13 (19 d) | missed | day +0 (2026-10-26, 18 d before end) | day +0 (2026-10-26, 18 d before end) |

Detected: model **3/8**, Behavior Agent **4/8**, either **5/8** (risk engine, reference: 8/8).

* Only the model: EMP007 S2_jobsearch_theft
* Only the Behavior Agent: MALEK L4_exfiltration_burst, OMAR L3_night_hoarding
* Both, Behavior Agent earlier: none; model earlier: none
* Neither: EMP006 S1_leak, EMP008 S4e_email_exfiltration, MALEK S3_keylogger

## False flags (days outside every attack episode)

| Score | False flag days | per employee per 30 days | Honest employees flagged | Flag days on attack days |
|---|---|---|---|---|
| model | 22 / 611 | 1.08 | EMP005, EMP011, RAMI | 4 / 122 |
| behavior | 14 / 611 | 0.69 | EMP005, RAMI | 16 / 122 |
| risk engine | 95 / 611 | 4.66 | EMP005, EMP011, RAMI | 54 / 122 |

A Behavior Agent flag lasts while the drift stays above the alarm line, so one alarm usually covers several days; a model flag is one day with one very rare event. Compare episodes found and honest employees flagged, not only day counts.

## Where they agree

| Days | Both flag | Model only | Behavior Agent only | Neither |
|---|---|---|---|---|
| attack days | 2 | 2 | 14 | 104 |
| normal days | 2 | 20 | 12 | 577 |

## Decision Agent: is the probability mapping informative? (leave-one-out)

Each Behavior Agent period of a simulated employee is labelled threat / benign (it overlaps an attack episode or not). The probability of each period is computed by the Decision Agent's mapping fitted on the OTHER periods only (decision_agent/calibration.py).

| Period | Truth | Probability (LOO) | Stages in order | Exfiltration events |
|---|---|---|---|---|
| PER-EMP005-2026-10-14 | benign | 0.7489 | 3 | 2 |
| PER-EMP007-2026-09-21 | benign | 0.8023 | 2 | 3 |
| PER-EMP009-2026-10-26 | threat | 0.6939 | 3 | 1 |
| PER-EMP010-2026-09-02 | benign | 0.5278 | 2 | 0 |
| PER-EMP010-2026-11-06 | threat | 0.4882 | 4 | 9 |
| PER-MALEK-2026-10-22 | threat | 0.4416 | 4 | 2 |
| PER-MALEK-2026-11-19 | threat | 0.4162 | 3 | 18 |
| PER-OMAR-2026-10-23 | threat | 0.204 | 3 | 21 |
| PER-RAMI-2026-09-22 | benign | 0.5296 | 3 | 0 |

Leave-one-out AUC of the probability: **0.1** on 9 periods (0.5 = no better than chance). With this few labelled periods the mapping does not separate threats from benign periods: its probabilities should not be trusted until analysts' verdicts on real cases are added (step 8).

## Reading (computed from the tables above)

* The two flags rarely fall on the same day: 2 attack days and 2 normal days have both. The model reacts to one very rare event; the Behavior Agent to evidence that keeps coming for days. On attack days, Behavior-only flags: 14, model-only: 2.
* Episodes found only by the Behavior Agent: MALEK L4_exfiltration_burst, OMAR L3_night_hoarding; only by the model: EMP007 S2_jobsearch_theft; by neither: EMP006 S1_leak, EMP008 S4e_email_exfiltration, MALEK S3_keylogger.
* Cost: the Behavior Agent raises 0.69 false flag days per employee per 30 days, the model 1.08. Honest employees flagged: Behavior Agent EMP005, RAMI; model EMP005, EMP011, RAMI (vacations, deadlines and new projects change behaviour too).
* The risk engine (reference) runs on its DEFAULT policy (no risk_policy.json calibrated for this dataset): it combines a sudden condition with its own slow clock and flags 8/8 episodes, at 4.66 false flag days per employee per 30 days.
* Neither score decides anything: the Risk & Decision Agent (decision_agent/) weighs both with the context and the cost of each action.

## Open issues

* 8 simulated episodes are too few for rates with useful confidence intervals; re-run on real data and on a larger simulated population (`cyberia/simulate/population.py`).
* The Behavior Agent score needs the employee's own card and 14 days of reference: attacks in the first weeks of an employee cannot be seen by it.
* Stage labels come from what was observed on model-flagged events (source, what happened, the model's most unusual input); they are a reading aid and have not been checked against analyst judgement.
