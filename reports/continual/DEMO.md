# Continual learning of the CYBERIA behaviour model - demonstration

**Synthetic results: simulated Data Agent users. They show that the pipeline works end to end; they do NOT prove real-world performance.**

Command: `python -m cyberia.continual_demo.demo --fresh` (outputs in `data/continual/demo/`, the real `data/continual/` registry is not touched).

## Setup

* Training company: 12 simulated users TR001-TR012 (seed 11), 2026-01-01 .. 2026-05-08. TR005 changes habits for good (new project, day 70); TR012 is a slow attacker (S4e: documents e-mailed to a personal address over several weeks, from day 40).
* Evaluation users, never trained on (seed 23): stability EV001-EV003, plasticity EV004-EV005 (new project / travel shift in April-May), attack EV006-EV010 (S1, S2, S3, S4e, S5).
* v1.0.0 = frozen base model calibrated on the verified clean baselines (first 30 days of each training user).
* Cycles: 2026-04-01, 2026-05-01; window 60 days ending 14 days before the cycle; last 14 days of the window = calibration only; replay 75% new / 25% anchors; LoRA r=16, alpha=32, dropout 0.05, targets self_attn.in_proj, self_attn.out_proj, linear1, linear2; λ(L2 to previous) 0.01; lr 0.001; shadow 7 days.

Suites:

| suite | users | days | windows | scored tokens | malicious tokens |
|---|---|---|---|---|---|
| stability | EV001, EV002, EV003 | 2026-01-31 .. 2026-05-08 | 34 | 1958 | 0 |
| plasticity | EV004, EV005 | 2026-04-02 .. 2026-05-08 | 10 | 539 | 0 |
| attack | EV006, EV007, EV008, EV009, EV010 | 2026-01-31 .. 2026-05-08 | 86 | 5091 | 98 |

## Cycle 2026-04-01 -> candidate 1.1.0: **ROLLBACK**

* Window 2026-01-17 .. 2026-03-17 (training until 2026-03-03, calibration 2026-03-04 .. 2026-03-17); 344 clean training user-days, 106 calibration user-days; effective user cap 10.0%.
* Replay: 42 new + 14 anchor windows (75% new); anchor sources {'baseline': 14}.
* Parameters: 98,304 trainable LoRA parameters / 644,182 frozen base parameters (15.3%).
* Training: validation denoising loss 0.22407 -> 0.12816 (best epoch 27 of 30, 33.4 s). Base weights verified bit-identical.

* Days excluded because the active version raised an alert: TR002 3, TR003 3, TR004 2, TR006 3, TR007 1, TR009 1, TR011 1.

Gate (each version with its own calibration on the same clean calibration window):

**stability** (34 windows, 1958 normal tokens, 0 malicious tokens) - FAIL: fpr: 0.00561798 -> 0.0061287 (+9.09%, limit +2%)

| metric | reference | candidate | delta | 95% CI of delta | relative |
|---|---|---|---|---|---|
| recon_loss | 0.05958 | 0.03829 | -0.02129 | [-0.03392, -0.01031] | -35.73% |
| fpr | 0.005618 | 0.006129 | 0.0005107 | [-0.002551, +0.003272] | +9.09% |

**plasticity** (10 windows, 539 normal tokens, 0 malicious tokens) - PASS: recon_loss improved +45.63%, CI [-0.054455214113343045, -0.019447825061830758] excludes 0

| metric | reference | candidate | delta | 95% CI of delta | relative |
|---|---|---|---|---|---|
| recon_loss | 0.08184 | 0.04449 | -0.03734 | [-0.05446, -0.01945] | -45.63% |
| fpr | 0.005566 | 0.005566 | 0 | [-0.005051, +0.005164] | +0.00% |

**attack** (86 windows, 4886 normal tokens, 98 malicious tokens) - FAIL: recall|S2_jobsearch_theft: 0.0870 -> 0.0652 (drop 25.00%, limit 2%)

| metric | reference | candidate | delta | 95% CI of delta | relative |
|---|---|---|---|---|---|
| recon_loss | 0.0834 | 0.04524 | -0.03816 | [-0.04528, -0.03172] | -45.75% |
| fpr | 0.007777 | 0.008391 | 0.000614 | [-0.002788, +0.00374] | +7.89% |
| recall | 0.07143 | 0.1122 | 0.04082 | [-0.01389, +0.1251] | +57.14% |
| recall|S1_leak | 0.1667 | 0.8333 | 0.6667 | [+0.6667, +0.6667] | +400.00% |
| recall|S2_jobsearch_theft | 0.08696 | 0.06522 | -0.02174 | [-0.08422, +0] | -25.00% |
| recall|S3_keylogger | 0.2222 | 0.2222 | 0 | [+0, +0] | +0.00% |
| recall|S4e_email_exfiltration | 0 | 0 | 0 | [+0, +0] | +0.00% |
| recall|S5_cloud_upload | 0 | 0.5 | 0.5 | [+0, +1] | +50000.00% |
| roc_auc|email | 0.7554 | 0.7594 | 0.004018 | [-0.06283, +0.0793] | – |
| pr_auc|email | 0.04314 | 0.06101 | 0.01787 | [-0.03476, +0.1267] | – |
| roc_auc|file | 0.4797 | 0.4659 | -0.01384 | [-0.1979, +0.08352] | – |
| pr_auc|file | 0.1319 | 0.1257 | -0.006276 | [-0.03401, +0.02593] | – |
| roc_auc|http | 0.9502 | 0.9478 | -0.002386 | [-0.03259, +0.02124] | – |
| pr_auc|http | 0.1368 | 0.1408 | 0.004003 | [-0.05233, +0.07991] | – |
| roc_auc|volume | 0.7931 | 0.8369 | 0.04385 | [+0.004577, +0.08908] | – |
| pr_auc|volume | 0.3452 | 0.3508 | 0.005583 | [-0.1009, +0.09785] | – |

## Cycle 2026-05-01 -> candidate 1.2.0: **PROMOTE**

* Window 2026-02-16 .. 2026-04-16 (training until 2026-04-02, calibration 2026-04-03 .. 2026-04-16); 334 clean training user-days, 113 calibration user-days; effective user cap 10.0%.
* Replay: 42 new + 14 anchor windows (75% new); anchor sources {'baseline': 14}.
* Parameters: 98,304 trainable LoRA parameters / 644,182 frozen base parameters (15.3%).
* Training: validation denoising loss 0.28656 -> 0.13667 (best epoch 30 of 30, 38.9 s). Base weights verified bit-identical.

* Days excluded because the active version raised an alert: TR001 1, TR002 2, TR005 3, TR006 3, TR007 3, TR009 3, TR011 1.

Gate (each version with its own calibration on the same clean calibration window):

**stability** (34 windows, 1958 normal tokens, 0 malicious tokens) - PASS: no primary metric degraded by more than 2%

| metric | reference | candidate | delta | 95% CI of delta | relative |
|---|---|---|---|---|---|
| recon_loss | 0.05958 | 0.03926 | -0.02032 | [-0.03307, -0.009446] | -34.11% |
| fpr | 0.004086 | 0.003064 | -0.001021 | [-0.00432, +0.001954] | -25.00% |

**plasticity** (10 windows, 539 normal tokens, 0 malicious tokens) - PASS: recon_loss improved +45.79%, CI [-0.055903842097123, -0.01752398451781605] excludes 0

| metric | reference | candidate | delta | 95% CI of delta | relative |
|---|---|---|---|---|---|
| recon_loss | 0.08184 | 0.04436 | -0.03747 | [-0.0559, -0.01752] | -45.79% |
| fpr | 0.003711 | 0.001855 | -0.001855 | [-0.005608, +0] | -50.00% |

**attack** (86 windows, 4886 normal tokens, 98 malicious tokens) - PASS: no recall drop above 2%

| metric | reference | candidate | delta | 95% CI of delta | relative |
|---|---|---|---|---|---|
| recon_loss | 0.0834 | 0.04602 | -0.03738 | [-0.04462, -0.03105] | -44.82% |
| fpr | 0.005731 | 0.005731 | 0 | [-0.00266, +0.002785] | +0.00% |
| recall | 0.03061 | 0.102 | 0.07143 | [+0.01031, +0.1301] | +233.33% |
| recall|S1_leak | 0.1667 | 0.5 | 0.3333 | [+0.3333, +0.3333] | +200.00% |
| recall|S2_jobsearch_theft | 0.02174 | 0.1304 | 0.1087 | [+0, +0.1915] | +500.00% |
| recall|S3_keylogger | 0.1111 | 0.1111 | 0 | [+0, +0] | +0.00% |
| recall|S4e_email_exfiltration | 0 | 0 | 0 | [+0, +0] | +0.00% |
| recall|S5_cloud_upload | 0 | 0 | 0 | [+0, +0] | +0.00% |
| roc_auc|email | 0.6958 | 0.7088 | 0.01304 | [-0.05079, +0.08208] | – |
| pr_auc|email | 0.04765 | 0.0571 | 0.009444 | [-0.05503, +0.1074] | – |
| roc_auc|file | 0.4718 | 0.5212 | 0.04939 | [-0.00251, +0.1168] | – |
| pr_auc|file | 0.1269 | 0.1337 | 0.006774 | [-0.0287, +0.044] | – |
| roc_auc|http | 0.949 | 0.9281 | -0.02088 | [-0.0665, +0.01137] | – |
| pr_auc|http | 0.1317 | 0.1105 | -0.02111 | [-0.07484, +0.05422] | – |
| roc_auc|volume | 0.7665 | 0.8114 | 0.04487 | [-0.0009327, +0.09976] | – |
| pr_auc|volume | 0.2979 | 0.324 | 0.02606 | [-0.0568, +0.1074] | – |

Shadow (7 days): alerts active 2, candidate 5 (both 0, only active 2, only candidate 5); then swapped in.

## Registry at the end

Active: **1.2.0**

| version | status | parent | decision |
|---|---|---|---|
| 1.0.0 | retired | – | (base) |
| 1.1.0 | rolled_back | 1.0.0 | ROLLBACK |
| 1.2.0 | active | 1.0.0 | PROMOTE |

## Limitations

* Synthetic data: the users come from the project's simulator; its habits are drawn around CERT r6.2 summary statistics (cyberia/simulate/reference.py). This dependency is isolated in cyberia/continual_demo; cyberia/continual never reads it. Real Data Agent data are needed before trusting any number here.
* Small data: about 20 tokens per user-day; a 99.9 % threshold calibrated on a few thousand tokens is close to their maximum, so false-positive rates and recalls are counts of a handful of tokens and the 2 % relative gates are very strict.
* The base model was trained on CERT; on simulated Data Agent data it is out of its domain, so a large first-cycle improvement of the reconstruction loss mostly measures this domain gap.
* Recall is token-level at the version's own 99.9 % threshold; it says nothing about the ranking or the reports of the daily pipeline, which still use the frozen model only.
* Data volume: about 42 new + 14 anchor windows of 128 tokens per cycle; cycle 2's training was still improving at the last epoch (max_epochs). Gate results on a few dozen windows are fragile: cycle 1 was rejected because ONE more false-positive token (stability FPR +9 %) and ONE fewer detected S2 token (recall 4 -> 3 tokens) crossed the 2 % limits.
* Because cycle 1 was rolled back, cycle 2 started again from the base model (parent 1.0.0) and the reservoir stayed empty: continuing from a previous adapter with the L2 penalty and reservoir sampling are covered by the tests (tests/test_continual_*.py), not by this demonstration.
* r=16 gives 98,304 trainable parameters, 15 % of this small base model (644,182). r=4 (24,576) and r=8 (49,152) are supported (`lora_r` / `lora_alpha` in data/continual/config.json) for comparison runs; they were not compared here.
* The slow attacker's days without any alert are 'clean' for the curation and can be learnt; the attack suite (other users, same scenario family) is the safeguard, and analyst labels (true_positive) remove known attack days.
