# Android Malware Scanner — integration guide

## What this adds

A new **Android** section in the CYBERIA SOC dashboard with three views:

| URL hash | View |
|---|---|
| `#/android` | Overview — 20 synthetic SOC users, their malicious-app counts, risk badges |
| `#/android/scan` | Global scan — 30 fresh synthetic apps, rescannable with one click |
| `#/android/user/USR01` | User detail — one user's full app inventory with per-app explanations |

For every malicious app the **Why?** panel shows:
- Which permissions / API-call patterns drove the classification
- A probability bar chart across all 5 classes (adware / banking / riskware / sms / benign)
- The active feature indicators for that specific app

**Before the model is uploaded** everything runs on a heuristic simulator — the
page is never blank and a banner tells the analyst the model is not live.
**After you drop `static_only_best.pt` into `models/`**, hit the reload button
(or restart the server) and all 20 user inventories plus every new scan will
use the real MAMC static branch automatically.

---

## Files to copy into the CYBERIA repo

```
multimodal/behavior_agent/dashboard/
├── android_malware.py          → behavior_agent/dashboard/android_malware.py
├── feature_columns.json        → behavior_agent/dashboard/feature_columns.json
└── static/
    └── android.js              → behavior_agent/dashboard/static/android.js
```

The patch files (`app_android_patch.py`, `app_android_patch.js`,
`index_android_patch.html`) document exactly what to edit in the existing
CYBERIA files.

---

## Step 1 — Copy the new files

```powershell
$CYBERIA = "C:\path\to\insider-threat-soc"   # adjust to your checkout

Copy-Item behavior_agent\dashboard\android_malware.py `
    "$CYBERIA\behavior_agent\dashboard\android_malware.py"

Copy-Item behavior_agent\dashboard\feature_columns.json `
    "$CYBERIA\behavior_agent\dashboard\feature_columns.json"

Copy-Item behavior_agent\dashboard\static\android.js `
    "$CYBERIA\behavior_agent\dashboard\static\android.js"
```

---

## Step 2 — Patch app.py (4 additions)

**A) Add the import** near the top of `behavior_agent/dashboard/app.py`:

```python
from behavior_agent.dashboard.android_malware import (
    scan          as android_scan,
    users_summary as android_users,
    user_detail   as android_user_detail,
    reload_model  as android_reload,
)
```

**B) Add four endpoints** inside `create_app()`, after the `/api/phish-status` endpoint:

```python
@app.get("/api/android/scan")
def android_scan_route(n: int = Query(30, ge=1, le=200), seed: int = Query(42)):
    return JSONResponse(android_scan(n=n, seed=seed))

@app.get("/api/android/users")
def android_users_route():
    return JSONResponse(android_users())

@app.get("/api/android/user/{user_id}")
def android_user_route(user_id: str):
    return JSONResponse(guard(android_user_detail, user_id))

@app.post("/api/android/reload")
def android_reload_route():
    return JSONResponse(android_reload())
```

---

## Step 3 — Patch index.html (2 additions)

**Option A** — copy the ready-to-use file:
```powershell
Copy-Item behavior_agent\dashboard\static\index_android_patch.html `
    "$CYBERIA\behavior_agent\dashboard\static\index.html"
```

**Option B** — apply manually:

1. Inside `<nav id="nav">`, after the Phishing `<a>` block, add:
```html
<a href="#/android" data-r="android">
 <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5">
   <rect x="4" y="1" width="8" height="14" rx="2"/>
   <circle cx="8" cy="12.5" r=".8" fill="currentColor" stroke="none"/>
   <path d="M6 1v-.5M10 1v-.5M5.5 4h5M5.5 6h5M5.5 8h3"/>
 </svg>Android
</a>
```

2. Before `</body>`, after the `lab.js` `<script>` tag, add:
```html
<script src="/static/android.js?v={{V}}"></script>
```

---

## Step 4 — Patch app.js (1 line)

Inside `route()` in `behavior_agent/dashboard/static/app.js`, add one line:

```js
if(page === "data") return dataPage();
if(page === "lab" && DEMO) return labPage();
if(page === "android") return _androidRoute(arg);   // ← add this
return casesPage();
```

---

## Step 5 — Hook up the real model (when weights are ready)

Place the trained checkpoint at `models/static_only_best.pt` inside the
multimodal project, or set the env variable before starting the dashboard:

```powershell
$env:MAMC_WEIGHTS = "C:\path\to\multimodal\models\static_only_best.pt"
uv run python -m behavior_agent.dashboard
```

The server reloads the model on the next request automatically — no restart
needed if you use the `/api/android/reload` POST endpoint (the UI will add a
reload button later).

The model checkpoint must be one of:
- A **UnimodalModel** state dict (keys `branch.*` + `head.*`) — this is what
  the Kaggle notebooks save as `static_only_best.pt`.
- A raw **StaticBranch** state dict plus a separate head (less common).

---

## Data already prepared (no model needed to test)

The 20 synthetic users are built deterministically at startup:

| User | Role | Apps | Malicious (simulated) |
|---|---|---|---|
| USR01 Alice Chen | SOC Analyst | 18 | ~4 |
| USR02 Bob Martinez | Network Engineer | 24 | ~6 |
| USR04 David Park | IT Administrator | 31 | ~9 |
| USR19 Samuel Osei | IT Administrator | 28 | ~8 |
| … | … | … | … |

Each user has a realistic app inventory biased toward the malware classes most
relevant to their role (e.g. IT admins have more riskware, SMS handlers have
more sms malware). Once the real model loads, every user's inventory is
re-scored with actual MAMC predictions and the counts update.
