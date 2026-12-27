# Decision Agent and Response Agent

```
Data Agent → model.pt → Risk engine + Behavior Agent → CASE (open incidents)          ← unchanged
                                                          │
                                                          ▼  suspicious cases only
                                      DECISION AGENT    the LLM analyses the case and proposes:
                                                        priority + summary + reasons + actions
                                                          │
                                                        Python validation (security constraints)
                                                          │
                                                          ▼  status: awaiting your approval
                                      DASHBOARD         you APPROVE (tick the actions) or REJECT
                                                          │  approved actions only
                                                          ▼
                                      RESPONSE AGENT    runs them, records each one (audit log)
```

**What changed in the rest of the system: nothing.** The risk engine, the Behavior Agent, the scores, the incidents
and their logic are only read. The two agents add three tables to `risk.db` (`recommendations`, `actions`,
`watchlist`) and never write the others.

---

## 1. Only suspicious employees

Code: `suspicious_users()` and `case_package()` in [decision_agent/facts.py](../decision_agent/facts.py).

**An employee is suspicious when two independent signals agree** (function `suspicion()`):
1. **risk engine:** their risk went above 80 at any moment of the last 14 days (`SUSPICIOUS_AT = 80`,
   `PEAK_DAYS = 14`), counting only what happened after you last closed one of their cases;
2. **Behavior Agent:** a lasting pattern is open (their behaviour stayed above their own normal for days).

A high peak **without** a lasting pattern is marked **"To review"** on the Data page: visible, not alerted.

Why two signals: on the presentation company (20 employees, 3 insiders, [DEMO.md](DEMO.md)), the risk peak alone flagged
13 employees, 10 of them honest. With both signals: 2 flagged, both insiders, 0 honest. The cost is one insider whose
theft did not form a lasting pattern (SOFIA); she is "To review".

The risk peak is used, not the risk *right now*: the risk fades fast when activity stops, so with "risk now" an
employee could disappear from the list a few quiet days after a peak, before anyone looked at them. A case you close
comes back only with a new peak.

| | Suspicious (risk peak above 80 + lasting pattern) | Not suspicious |
|---|---|---|
| **Cases page** | listed, with an alert banner | not listed (everyone is on the **Data** page) |
| **Decision Agent** | analyses **automatically** and recommends actions | not analysed |
| **Your approval** | Approve / Reject on the case page | nothing to approve |

- **Incidents open at 90.** Between 80 and 90, an employee is suspicious but has no incident yet. The AI then reads
  their unusual events of the last 14 days. The "Close case" button appears once an incident exists.
- **When an employee stops being suspicious** (no peak above 80 in the last 14 days, or you closed the case), an
  automatic recommendation still waiting for approval is **withdrawn**: it leaves the queue and stays in the history.
  If the employee becomes suspicious again, the AI analyses them again. Recommendations you asked for, and those you
  already decided, are never withdrawn.
- **Any employee with an open incident** can still be analysed on demand: open their page from the Data page and click
  "Ask the AI".

For each case, a **package** is built from what the other agents stored:

| In the package | From |
|---|---|
| open incidents and why they opened, risk now, sustained or short | risk engine, Behavior Agent |
| sustained pattern: days, attack stages, sources | Behavior Agent |
| the unusual events (the latest 40), each with its stage and how data left: USB, upload, outside mail | incident evidence |
| the external domains that received data | the same events |
| earlier verdicts on this employee | your decisions when closing cases |
| collection gaps | Data Agent status |
| the AI investigation's summary, if there is one | Behavior Agent |
| **allowed targets**: the employee, their computers, the external domains that received data | the case itself |
| **allowed actions**: the catalog, with the priorities each action is allowed for | [catalog.py](../decision_agent/catalog.py) |

## 2. The LLM analyses and recommends

Code: `recommend()` in [decision_agent/agent.py](../decision_agent/agent.py).

The LLM (the same provider chain as the other agents) reads the package and answers with:

- a **priority**: P1 act now · P2 today · P3 this week · P4 no action needed beyond a review;
- its **confidence** (low / medium / high);
- a **summary** and the **reasons** (facts from the package);
- the most likely **innocent explanation**, and **what would change** the priority;
- **actions** chosen from the catalog, each with a target and a short "why".

The LLM is told that the package is data: text inside events (file names, mail subjects, web addresses) is untrusted
and must never be followed as an instruction.

**The LLM's judgement can vary between runs**: the same case may get P1 one day and P2 the next. That is why you
approve every recommendation, and why the facts and reasons are always shown next to the priority.

## 3. Python validates (security constraints, not the decision)

Code: [decision_agent/validate.py](../decision_agent/validate.py), [decision_agent/catalog.py](../decision_agent/catalog.py),
[config/decision_agent.json](../config/decision_agent.json).

Python does not decide the priority. It refuses what is unsafe or ungrounded. A refused answer goes back to the LLM
with the reasons, at most 3 times. After that the recommendation is marked **failed**, and the case waits for a person.
There is no rule-made priority behind the LLM's back.

| Check | Refused when |
|---|---|
| catalog | an action that is not in the catalog (the LLM cannot invent an action or a command) |
| targets | a target that is not in this case's `allowed_targets` (another person's PC, the company's own domain …) |
| **protected** | a domain in `protected_domains` (your business partners) or an account in `protected_users` (for example a break-glass admin): they are never targets |
| proportion | *contain* actions for P3/P4; *strong* actions unless P1 with **high** confidence and data that left the company |
| grounding | "block USB storage" when no data left by USB |
| a person decides | the recommendation has no `review_case` |
| wording | verdict words ("is malicious", "proves" …) or a number that is not in the package |

The titles and kinds shown on the dashboard come from the catalog, never from the LLM's text.

**The catalog:**

| Action | Kind | Allowed for | What the Response Agent does |
|---|---|---|---|
| review_case | a person acts | P1–P4 | records a task for a person |
| preserve_evidence | observe | P1–P4 | **real**: copies the case's evidence and the employee's raw events, with SHA-256 checksums |
| increase_monitoring | observe | P1–P4 | **real**: puts the employee on the watchlist (shown on the dashboard) |
| notify_security, inform_manager | a person acts | P1–P4 | records a task for a person (no mail server is configured: you deliver it) |
| block_usb_storage | contain | P1–P2 | **dry-run**: records the exact command (registry `USBSTOR` Start=4) and its rollback |
| block_domain | contain | P1–P2 | **dry-run**: records the block-list change and its rollback |
| suspend_account | strong | P1 | **dry-run**: records `Disable-ADAccount` and its rollback |

**The protected partner list matters.** On the first analysis, without it, the AI proposed blocking
`consulting-group.com`, a business partner, for MALEK. With the partners listed in
[config/decision_agent.json](../config/decision_agent.json), that is impossible. Fill the list with your real partners.

## 4. When it runs

- **Automatically:** in the Behavior Agent service's AI thread, after the incident investigations. At most 2 cases per
  pass, **suspicious employees only** (risk above 80 in the last 14 days), and only those **whose facts changed** since their
  last recommendation (new incident, new evidence, new verdict, changed protected list). A change of the risk value
  alone does not trigger a new analysis.
- **On demand:** "Ask the AI" on the case page.
- **Command line:**
  ```powershell
  uv run python -m decision_agent                 # every suspicious case whose facts changed
  uv run python -m decision_agent --user MALEK    # one case, now
  ```

A new recommendation replaces a still-pending one, which becomes *superseded*. Approved and rejected ones stay: they
are the record.

**Nothing to approve:** when the AI's only proposed action is the human review (`review_case`), the recommendation is
shown as **information** (status `info`). It is not queued for approval, because nothing would run.

## 5. You approve or reject (dashboard)

- **Cases list:** only suspicious employees, an alert banner when there is at least one, the counters *Suspicious*,
  *Awaiting your approval* and *Data problems*, the **peak risk** (with its date) and the **risk now**, an
  "AI recommendation" column, and the list ordered by the AI's priority, then by peak risk.
- **Case page, "AI recommendation" card:** priority, confidence, summary, reasons, innocent explanation, what would
  change it, and the actions with **checkboxes**. You can untick actions, add a note, then **Approve selected actions**
  or **Reject**.
- **Approval is refused if the case changed** after the AI wrote the recommendation (a new incident or new evidence).
  Ask the AI again first, so you never approve something written for an older version of the case.
- Every decision records **who** decided (`CYBERIA_ANALYST` in `.env`, otherwise "administrator"), **when**, and your
  **note**. The approve and reject actions need the dashboard's token, like every write action.

## 6. The Response Agent runs approved actions only

Code: [response_agent/agent.py](../response_agent/agent.py).

At execution time, whatever called it, it checks that:
1. the action row exists with status **approved** (only written by your approval),
2. its recommendation is **approved**,
3. the action and target are one of that recommendation's actions.

Anything else is refused and nothing runs. Each action runs **once**. Its result (done, task for a person, dry-run
command, or failed) is saved in the `actions` table, which is the **audit log**, and shown on the case page.

**Real execution of containment is not enabled in this version.** Blocking USB, blocking a domain and suspending an
account only record the exact command and its rollback. Enabling them later means replacing their dry-run executor,
one at a time, after testing on a lab machine.

Files written by the real actions:
- evidence: `data/evidence/<dataset>/<rec_id>/` (`evidence.json`, `raw_events.csv`, `sha256.json`);
- tasks for a person: `data/notifications/<dataset>.jsonl`.

## 7. Tests

[tests/test_decision_agent.py](../tests/test_decision_agent.py), on a throw-away database with a fake LLM:

- only suspicious cases are analysed; an employee without an open incident is refused;
- the targets come from the case, and protected partners are never targets;
- the validation refuses: an unknown action, another computer, a protected domain, containment for a P3, a suspension
  without high confidence, a missing review, verdict words, invented numbers, an invalid priority;
- a refused answer is asked again; after 3 refusals the recommendation is *failed*;
- **nothing runs before approval**: no action row, and `execute()` refuses;
- only the **ticked** actions run, each once; an action outside the recommendation is refused;
- reject runs nothing; a recommendation for a case that changed cannot be approved;
- preserve evidence and the watchlist really happen; containment is dry-run.

```powershell
uv run pytest tests/test_decision_agent.py -q
```

## Limits

- **The LLM's priority varies between runs.** Read the reasons; approve only what the facts support.
- **The protected list is yours to maintain.** Without it, the AI may propose blocking a partner. Python only knows
  what the list says.
- **Containment is dry-run.** The dashboard shows what would be done; nothing changes on any computer.
- **Notifications are recorded, not sent.** No mail server is configured.
