# Honest test of the completed Behavior Agent (2026-12-08)

Data: unified dataset, final scores up to 2026-12-06. Ground truth = the generators' labels (never given to the agent).
Weekly reading: last 16 complete weeks (W34 → W49), reference = the first 6 weeks shown, LLM = NVIDIA Nemotron / Groq.

## 1. Attention priority (model only, L1)

| Employee | Truth | Priority |
|---|---|---|
| EMP010 | slow hoarding (USB), W42–W47 | 5.75 investigate |
| SYNTH01 | LLM-generated attack, W49 | 5.59 investigate |
| EMP001 | job search + theft, W46–W49 | 2.68 review |
| EMP006 | leak, W48 | 2.18 normal |
| EMP007 | job search + theft, W44–W48 | 1.17 normal |
| EMP008 | email exfiltration, W44–W48 | 0.00 normal |
| EMP009 | slow job search, W41–W47 | 0.00 normal |
| EMP003 | keylogger, W49 | 0.14 normal |
| EMP002, EMP004, EMP005, EMP011 | honest | 0.23, 0.26, 0.00, 0.00 normal |

The model alone misses the slow and email-based insiders (EMP007, EMP008, EMP009).

## 2. Weekly reading (L3 + L4): does it see the slow changes?

| Employee | Truth | What the reading found (week it says the change started) |
|---|---|---|
| EMP001 | W46–W49 | job sites W46, uploads W46, USB W47: correct |
| EMP007 | W44–W48 | job sites W44, USB copies W46: correct |
| EMP008 | W44–W48 | emails to outside W43, emails sent W45: correct |
| EMP009 | W41–W47 | job sites growing from W40 (12 → 42 per week): correct |
| EMP010 | W42–W47 | USB copies W42: correct |
| EMP006 | W48 (1 week) | very early / late activity W48: partly |
| EMP003 | W49 (week not complete) | cannot be seen yet |

Every slow insider is described, at the right week.

## 3. But: it cannot tell them apart from honest employees

All 4 honest employees were also judged "worth a look" (after 3 versions of the prompt and code checks).
Their weeks really vary: EMP011 had one week with 7 USB copies and 33 file events (W46); EMP005 one week with 8 job-site
visits and 14 cloud requests (W44). Separating "a few big weeks" from "steady growth" needs either a size measure
(statistics, which the project does not want) or a human.

**Conclusion.** The weekly reading is a good *description* (it finds the slow changes the model misses and says since
when), but with this simulated data it is *not selective*: as an automatic trigger for the LLM report, it would select
every employee (12 reports of ~79 000 characters of evidence each, every week).

## 4. Live vs final (L1)

Live and final scores agree on 97 % (12:00, 15:00) to 99 % (24:00) of alert decisions; live gives a few more alerts and
almost never misses one (`reports/experiments/live_vs_final/REPORT.md`).
