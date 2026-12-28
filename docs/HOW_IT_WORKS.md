# How the Behavior Agent works

This document explains, step by step, how CYBERIA decides that an employee's behaviour is unusual. It covers the model,
the score of each event (the "surprise"), the limit, the personal cards, the ranking and the LLM. The examples use real
results for employee **EMP001** (activity from 2026-10-05 to 2026-12-06).

> In one sentence: **the model gives an error, the personal card says how big that error is for this person, and a fixed
> limit decides if it is an alert.** The LLM only explains. It never changes a score.

---

## 1. The big picture

```
 TRAINED ONCE (frozen)                                   EVERY NIGHT
 ─────────────────────                                   ───────────
 CERT r6.2 data                       today's events of each employee
      │                                        │
      ▼                                        ▼
 model learns "normal"            1. model rebuilds each event  ──► error per input
 + generic ruler                  2. error ÷ ruler (personal card)  ──► surprise
 + one limit per source           3. surprise ≥ limit ?  ──► ALERT / normal
                                  4. alerts ──► points ──► ranking (review / investigate)
                                  5. top-ranked employees ──► LLM explanation
                                  6. clean old days ──► update personal cards (for the next nights)
```

There are two separate phases:

| Phase | When | What changes |
|---|---|---|
| **A. Training the model** | Once, in the past, on the CERT r6.2 dataset | The model learns. Then it is **frozen**. |
| **B. Nightly scoring** | Every night, on our employees | Nothing in the model changes. Only the **personal cards** are updated. |

The model and the personal cards are **not trained together**. A personal card is an average computed from the frozen
model's results. It is not training.

---

## 2. Phase A: how the model was trained (once)

### 2.1 Each event becomes a token

Preprocessing turns every event into a list of numbers (a *token*). There are 6 sources:

| Source | One token = | Examples of inputs |
|---|---|---|
| logon | one logon / logoff | hour, outside work time, logon while another session is open |
| email | one email | send or view, external recipient, attachment, BCC, large size, number of recipients |
| USB device | one connect / disconnect | hour, number of files on the drive |
| file | one file action | copy to USB, copy from USB, file type |
| web | the visits of one hour | number of requests, new domains, upload, category (cloud storage, job search…) |
| daily summary | one per day | how many events of each kind today, compared with the person's previous 30 days |

### 2.2 Tokens are put in order, per user

The tokens of one user are put in time order, in windows of up to **128 events**. So the model always sees an event
**together with the same user's previous events**.

### 2.3 The training game: "repair the damaged event"

- About **30 %** of the events are damaged on purpose. Some values are swapped, some get random noise, and some have
  their hour moved by 3 to 12 hours.
- The model must **rebuild the original event** from the other events around it.
- To win this game, the model must learn **what is normal** for a user, given what that user did before.

### 2.4 Working without knowing the user

In 20 % of the training, the model was **not told who the user is**. So it also learnt to work for an
**"unknown user"**. All our employees are unknown to the model. It scores them as unknown users, using their previous
events as context.

### 2.5 After training: the generic ruler and the limits

The frozen model scored a large set of **normal** training events. Two things were measured and saved in the config file:

1. **The generic ruler (scale):** the normal size of the rebuild error, for every input of every source.
2. **The limit of each source:** the surprise value that only **0.1 %** of normal events reach (the 99.9 % quantile,
   `alert_quantile = 0.999`).

| Source | Limit (`alert_thresholds_fit`) |
|---|---|
| daily summary | **3.59** |
| USB device | **3.78** |
| logon | **3.96** |
| email | **4.13** |
| web | **4.60** |
| file | **4.77** |

**These limits are fixed.** They are the same for every employee and every night. No code writes them again, and the
model's "adaptive" option is switched off. They would change only with a new model version (see section 9).

---

## 3. Phase B, step 1: the model rebuilds each event

Every night, the day's events are turned into tokens and put **after the employee's previous events** (up to 127 of them).
The model tries to rebuild each event:

- If the event looks like this person's usual behaviour, the rebuild is good and the **error is small**.
- If the event is strange for this person, the rebuild is bad and the **error is big**.

The model gives **one error per input**. For example, an email has one error for "BCC", one for "external", one for the
hour, and so on.

---

## 4. Step 2: from error to **surprise**

A raw error has no meaning alone: some inputs always have big errors, others always small ones. So each error is
measured with a **ruler**, the normal error size for that input:

```
for each input:     value = log1p( error ÷ ruler )        (log1p(x) = log(1 + x), it squeezes big numbers)
surprise          = average of the 3 biggest values
```

**Illustration (made-up numbers, to show the calculation):**

| Input | error ÷ ruler | log1p |
|---|---|---|
| uses BCC | 600 | **6.40** |
| number of recipients | 450 | **6.11** |
| hour | 700 | **6.55** |
| external | 2 | 1.10 |
| attachment | 1 | 0.69 |

Surprise = average of the 3 biggest = (6.55 + 6.40 + 6.11) ÷ 3 = **6.35**.

The input with the biggest value is the **most unexpected input** (shown on the results page).

The model also gives a **risk** for each event: where its surprise falls among the model's normal training events
(1.0 = rarer than almost all of them).

---

## 5. Step 3: compare the surprise with the **limit**

```
surprise ≥ limit of its source   →  ALERT
surprise <  limit                →  normal
```

### Provisional alerts

A new employee has little history. Some inputs mean "more than usual for this person" (for example the daily summary's
"3.8× the 30-day average"). With no history, these inputs are not reliable. So:

> If the employee has **less than 30 days** of history **and** the most unexpected input needs history, the alert is
> **provisional**. It is shown, but it gives **0 points**.

Real example: SYNTH01 started on 2026-12-02. Its first logon had surprise 6.62 (limit 3.96), but the main reason was
"has a previous event". With 0 days of history, this alert is provisional.

---

## 6. The **personal cards**: one ruler per person

### 6.1 Why

The generic ruler describes the CERT users, not our employees. An employee whose normal work is simply different (more
emails, other hours) would get alerts every day. Before the cards, we measured about **0.7 false alerts per employee
per day**.

### 6.2 What a card is

A card is **a personal ruler**: for every input of every source, the normal error size **for this employee**. The card
replaces the generic ruler in the surprise formula. **The limit does not change.**

### 6.3 How a card is computed (every night)

The card used on day *d* learns only from:

- **clean days**: days with no firm alert on any source;
- days between **d − 60** and **d − 14**. The last 14 days are a **quarantine**, so a change that starts today is
  still judged with the old card for 2 weeks, and alerts have time to be checked before anything is learnt;
- errors **clipped** at 10× the generic ruler, so one extreme event cannot change the card much.

Then the employee's own errors are mixed with the generic ruler:

```
card = ( sum of own errors  +  50 × generic ruler ) ÷ ( number of own events  +  50 )
```

- With **few** own events, the card stays close to the generic ruler.
- After **50** own events of a source, half of the card is the person's own habits.
- With **no** clean history, the card **is** the generic ruler (exactly what an unknown employee gets).

### 6.4 Real example: EMP001's card

Learnt from **20 clean days** (2026-10-06 → 2026-11-21), in force since 2026-12-05.

| Source | Own normal events | Weight of own habits | Ruler vs generic | Limit |
|---|---|---|---|---|
| logon | 46 | 48 % | ×0.956 | 3.96 |
| email | 116 | 70 % | ×1.376 | 4.13 |
| USB device | 2 | 4 % | ×1.010 | 3.78 |
| file | 3 | 6 % | ×0.996 | 4.77 |
| web | 29 | 37 % | ×1.215 | 4.60 |
| daily summary | 20 | 29 % | ×1.055 | 3.59 |

How to read it:

- **email ×1.376:** on average, EMP001's normal emails are more varied than a CERT user's. So most email errors look
  **smaller** for EMP001.
- **USB / file (2–3 events):** too few own events, so the card is almost the generic ruler.
- The ×1.376 is an **average over all email inputs**. Each input has its own value. EMP001 never used BCC before, so for
  the "BCC" input the personal ruler is **smaller** than the generic one, and a BCC email looks **more** surprising for
  EMP001 (see example 7.2).

---

## 7. Real examples from EMP001

| Time | Source | What happened (logs) | Surprise, generic ruler | Surprise, personal card | Limit | Verdict |
|---|---|---|---|---|---|---|
| 2026-11-06 19:05 | email | Viewed a large email | 4.94 | **4.11** | 4.13 | **normal** |
| 2026-11-11 13:07 | web | Upload to box.com and wetransfer.com (cloud storage) | 6.31 | **6.41** | 4.60 | **ALERT** |
| 2026-11-17 11:38 | email | Sent an email with **BCC** (first BCC ever) | 5.90 | **6.42** | 4.13 | **ALERT** |
| 2026-11-27 | daily summary | 6 files to USB (3.8× the 30-day average), first web upload | 4.70 | **4.87** | 3.59 | **ALERT** |
| 2026-12-02 11:51 | logon | Logon while another session was open | 5.63 | **5.65** | 3.96 | **ALERT** |

### 7.1 The card removed a false alert

On 2026-11-06, EMP001 viewed a large email. With the generic ruler the surprise was **4.94**, above the email limit
4.13, so it would have been an alert. EMP001 often receives large emails, so with the personal card the surprise is
**4.11**, just under the limit, and the verdict is **normal**.

### 7.2 The card made a real change more visible

On 2026-11-17, EMP001 sent an email with BCC for the first time. EMP001's personal ruler for "BCC" is small (they never
used it), so the surprise **went up** from 5.90 to **6.42**. It is a clear **ALERT**. The most unexpected input is "uses BCC".

### 7.3 The daily summary

On 2026-11-27, the day's summary showed 6 files copied to USB (3.8× EMP001's 30-day average) and a first web upload.
Surprise **4.87** ≥ 3.59 → **ALERT**. This is an "unusual day", which gives points (next section).

---

## 8. From alerts to a decision: points and ranking

One alert alone does not decide anything. Alerts are turned into **points per day**:

| What happened that day | Points |
|---|---|
| Daily summary alert (an unusual day) | **2.5** |
| Alert burst: at least 3 firm event alerts, and more than the person's own maximum of the previous 30 days (needs ≥ 14 days of history) | **1.5** |
| Provisional alerts | 0 |

Points **lose half their value every 7 days**, and only the last **28 days** count:

```
value today = points × 0.5 ^ (age in days ÷ 7)
score       = sum of the values of the last 28 days
```

| Score | Decision |
|---|---|
| ≥ 5.0 | **investigate** |
| ≥ 2.5 | **review** |
| < 2.5 | normal |

**EMP001 on 2026-12-06:**

| Day | Why | Points | Age | Value today |
|---|---|---|---|---|
| 2026-11-27 | unusual day | 2.5 | 9 days | 1.03 |
| 2026-11-26 | unusual day | 2.5 | 10 days | 0.93 |
| 2026-11-17 | unusual day | 2.5 | 19 days | 0.38 |
| 2026-11-16 | unusual day | 2.5 | 20 days | 0.35 |
| | | | **Score** | **2.68 → review** |

Example: 2.5 × 0.5^(9 ÷ 7) = 2.5 × 0.41 = 1.03.

All the employees on 2026-12-06:

| Employee | Score | Decision |
|---|---|---|
| SYNTH01 | 5.59 | investigate |
| USER | 3.54 | review |
| EMP001 | 2.68 | review |
| DELL | 2.05 | normal |
| EMP004 | 0.26 | normal |
| EMP002 | 0.23 | normal |
| EMP003 | 0.14 | normal |

---

## 9. The LLM: explaining, not scoring

The top-ranked employees get a report. The LLM (NVIDIA Nemotron, with Groq and a local Ollama model as backups) receives:

- the alerts with their real log details (time, file names, websites, recipients…);
- the numbers: surprise, limit, most unexpected input;
- the personal card summary and the ranking.

It writes a summary, a reason for each suspicious event, a probable scenario and innocent explanations. Its answer is
**checked by code** before it is accepted:

- every event it cites must exist;
- every number it writes must be in the evidence;
- the scenario must be from the known list;
- some phrases are forbidden (for example calling a hypothesis a fact).

The LLM is **never told** if an employee is real or simulated. **It does not change any score or decision.**

Real example (EMP001, event E25): *"Email send with BCC (first BCC observed); top feature 'has_bcc' (uses BCC),
personal card (79 own events), firm alert."*

---

## 10. Where the LoRA adapter fits

The adapter is the only part that could ever **update the model itself**:

- once a month, a small add-on (LoRA) is trained on the employees' clean days, mixed with older data so the model does
  not forget;
- the new version gets its **own** ruler and limits, calculated again with the same 99.9 % rule;
- it is used only if it passes a **safety gate**: it must not get worse on normal data (≤ 2 %), it must get better on
  the new data (≥ 1 %), and it must not miss more known attacks (≤ 2 %).

It is built and tested (`behavior_agent/continual/`) but **not connected** to the nightly pipeline. Today every score comes from
the frozen model.

---

## 11. Known limits

- **EMP003** (simulated keylogger) was **not detected**: its events stayed under the limits.
- Honest employees can get **one false "review" day** now and then.
- Sources with very few events (USB, files) keep an almost generic ruler, so personal habits there are not learnt yet.
- A new employee is judged with the generic ruler for at least 14 days, and their history-based alerts give 0 points
  for 30 days.

---

## 12. Where to see the results

- **All employees, alerts, cards and LLM reasoning:** `reports/unified/all_events.html`
  (rebuilt after every nightly run, or by hand: `python -m behavior_agent.all_events_page`)
- **Top-ranked employees report:** `reports/unified/latest.html`
- **Raw scores of every event:** `data/pipeline/unified/personal_scores.csv`
- **Personal cards:** `data/pipeline/unified/cards.json`
