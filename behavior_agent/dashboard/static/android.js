"use strict";
// Android Malware Scanner — 4 views:
//   #/android                      → overview: 20-user table
//   #/android/user/USRxx           → one user's 50 fixed apps
//   #/android/user/USRxx/app/N     → full app detail (3 modalities + explanation)

// ── constants ────────────────────────────────────────────────────────────────
const MCOL  = { adware:"var(--src-http)", banking:"var(--crit)", riskware:"var(--src-file)", sms:"var(--src-email)", benign:"var(--good)" };
const MICON = { adware:"📢", banking:"🏦", riskware:"⚠️", sms:"✉️", benign:"✅" };
const MODALITY_LABELS = { tab:"📋 Tabular (static features)", img:"🖼 Image (DEX rendering)", seq:"🔤 Sequence (API calls)" };

// ── shared helpers ────────────────────────────────────────────────────────────

function mBadge(verdict, level) {
  const cls = level==="crit"?"lv-crit":level==="warn"?"lv-warn":"lv-good";
  return `<span class="badge ${cls}"><i></i>${MICON[verdict]||"?"} ${esc(verdict)}</span>`;
}

function confBar(conf, level, width="80px") {
  const pct = Math.round(conf*100);
  const col = level==="crit"?"var(--crit)":level==="warn"?"var(--warn)":"var(--good)";
  return `<div class="bar" style="min-width:${width};display:inline-block;vertical-align:middle"><span style="width:${pct}%;background:${col}"></span></div> <span class="num small">${pct}%</span>`;
}

function probBars(probs, highlight) {
  return Object.entries(probs).sort((a,b)=>b[1]-a[1]).map(([cls,p])=>{
    const pct=Math.round(p*100), col=MCOL[cls]||"var(--ink2)";
    const bold = cls===highlight ? "font-weight:600" : "";
    return `<div style="display:grid;grid-template-columns:72px 1fr 36px;gap:4px;align-items:center;margin:3px 0;font-size:12px;${bold}">
      <span>${esc(cls)}</span>
      <div class="bar"><span style="width:${pct}%;background:${col}"></span></div>
      <span class="num" style="color:${col}">${pct}%</span></div>`;
  }).join("");
}

function modalityTag(v) {
  const map = { clean:"lv-good", suspicious:"lv-crit", uncertain:"lv-warn" };
  const icon = { clean:"✅", suspicious:"🔴", uncertain:"⚠️" };
  return `<span class="badge ${map[v]||""}" style="font-size:11px"><i></i>${icon[v]||"?"} ${esc(v)}</span>`;
}

function riskBadge(level) {
  const map={crit:"lv-crit",warn:"lv-warn",good:"lv-good"};
  const label={crit:"High risk",warn:"At risk",good:"Clean"};
  return `<span class="badge ${map[level]||""}"><i></i>${label[level]||level}</span>`;
}

function actionBadge(action) {
  if (!action) return `<span class="mut small">—</span>`;
  const map = { reviewed:"lv-good", quarantined:"lv-crit", dismissed:"lv-warn" };
  const icon = { reviewed:"✔", quarantined:"🔒", dismissed:"✗" };
  return `<span class="badge ${map[action]}">${icon[action]} ${esc(action)}</span>`;
}

function modelBanner(r) {
  if (!r.model_note) return "";
  return `<div class="banner" role="status" style="margin-bottom:12px"><b>ℹ</b><span>${esc(r.model_note)}</span></div>`;
}

function fusionWeights(w) {
  if (!w) return "";
  return `<span class="small mut" style="margin-left:12px">Fusion weights: tabular ${Math.round(w[0]*100)}% · image ${Math.round(w[1]*100)}% · sequence ${Math.round(w[2]*100)}%</span>`;
}

// ── class tiles ───────────────────────────────────────────────────────────────
function classTiles(apps) {
  const bc={};
  for (const a of apps) bc[a.verdict]=(bc[a.verdict]||0)+1;
  return ["adware","banking","riskware","sms"].map(cls=>{
    const n=bc[cls]||0;
    return `<div class="tile"><div class="l" style="color:${MCOL[cls]}">${MICON[cls]} ${cls}</div>
      <div class="v" style="color:${MCOL[cls]}">${n}</div><div class="d">apps flagged</div></div>`;
  }).join("");
}

// ── how-it-works footer — removed per user request ───────────────────────────
const HOW = "";

// ═══════════════════════════════════════════════════════════════════════════════
// VIEW 1 — Overview: 20-user table
// ═══════════════════════════════════════════════════════════════════════════════

async function androidPage(quiet=false) {
  const M=$("#main");
  if (!quiet) M.innerHTML=`<div class="head"><h1>Android Malware Scanner</h1></div>`+loading(6);
  let r;
  try { r=await api("/api/android/users"); }
  catch(e) { if(!quiet) M.innerHTML=`<div class="head"><h1>Android Malware Scanner</h1></div>`+errorState(e,"androidPage()"); return; }

  const profileBadge = p => {
    const map = { clean:"lv-good", low:"lv-warn", medium:"lv-serious", high:"lv-crit" };
    const icon = { clean:"✅ No risk", low:"⚠️ Low", medium:"🔶 Medium", high:"🔴 High" };
    return `<span class="badge ${map[p]||""}" style="font-size:11px"><i></i>${icon[p]||p}</span>`;
  };

  const userRow = u => `
    <tr class="click" onclick="location.hash='#/android/user/${encodeURIComponent(u.id)}'">
      <td><b>${esc(u.name)}</b><div class="small mut">${esc(u.id)}</div></td>
      <td class="small mut">${esc(u.role)}</td>
      <td class="n">${u.n_devices}</td>
      <td class="n">${u.total}</td>
      <td class="n" style="color:${u.malicious>0?"var(--crittx)":"var(--goodtx)"};font-weight:${u.malicious>0?700:400}">${u.malicious}</td>
      <td class="n" style="color:var(--goodtx)">${u.benign}</td>
      <td>${profileBadge(u.risk_profile)}</td>
      <td class="n small mut">${u.acted_on||0} actioned</td>
      <td><span class="btn">View →</span></td>
    </tr>`;

  M.innerHTML=`
    <div class="head">
      <div>
        <h1>Android Malware Scanner</h1>
        <div class="sub">3-modality MAMC · ${r.total_users} users · 50 apps each · ${r.total_malicious_apps} malicious apps total
          ${r.model_loaded?" · ✅ Live model":" · ⚠ Simulated scores"}${fusionWeights(r.fusion_weights)}</div>
      </div>
    </div>
    ${modelBanner(r)}
    <div class="tiles">
      <div class="tile act"><div class="l">Users at risk</div><div class="v">${r.users_at_risk}</div><div class="d">of ${r.total_users}</div></div>
      <div class="tile"><div class="l">Malicious apps</div><div class="v" style="color:var(--crittx)">${r.total_malicious_apps}</div><div class="d">across all users</div></div>
      <div class="tile"><div class="l">Clean users</div><div class="v" style="color:var(--goodtx)">${r.total_users-r.users_at_risk}</div><div class="d">no malicious apps</div></div>
    </div>
    <div class="card">
      <h2>Users</h2>
      <p class="desc">Click any row to see the user's 50 apps scored across all 3 modalities.</p>
      <div style="overflow-x:auto"><table>
        <thead><tr>
          <th>Name</th><th>Role</th><th class="n">Devices</th><th class="n">Apps</th>
          <th class="n">Malicious</th><th class="n">Benign</th><th>Risk profile</th><th class="n">Actions</th><th></th>
        </tr></thead>
        <tbody>${r.users.map(userRow).join("")}</tbody>
      </table></div>
    </div>
    ${HOW}`;
}

// ═══════════════════════════════════════════════════════════════════════════════
// VIEW 2 — User detail: 50 fixed apps
// ═══════════════════════════════════════════════════════════════════════════════

async function androidUserPage(userId, quiet=false) {
  const M=$("#main");
  if (!quiet) M.innerHTML=`<div class="head"><h1>Android Malware Scanner</h1></div>`+loading(8);
  let r;
  try { r=await api(`/api/android/user/${encodeURIComponent(userId)}`); }
  catch(e) { if(!quiet) M.innerHTML=`<div class="head"><h1></h1></div>`+errorState(e,`androidUserPage('${userId}')`); return; }

  const appRow = a => {
    const mal=a.malicious;
    const agree=[a.tab_verdict,a.img_verdict,a.seq_verdict].filter(v=>v!=="clean").length;
    const uploadedTag = a.uploaded ? `<span class="badge" style="font-size:10px;margin-left:4px">↑ uploaded</span>` : "";
    return `<tr class="click" onclick="location.hash='#/android/user/${encodeURIComponent(r.id)}/app/${a.idx}'">
      <td><code style="font-size:12px">${esc(a.app)}</code>${uploadedTag}</td>
      <td>${mBadge(a.verdict, a.level)}</td>
      <td>${confBar(a.confidence, a.level)}</td>
      <td style="white-space:nowrap">
        ${modalityTag(a.tab_verdict)}
        ${modalityTag(a.img_verdict)}
        ${modalityTag(a.seq_verdict)}
      </td>
      <td class="small">${mal?`<b style="color:var(--crittx)">${agree}/3 suspicious</b>`:`<span style="color:var(--goodtx)">clean</span>`}</td>
      <td>${actionBadge(a.action)}</td>
      <td><span class="btn" style="font-size:12px">Details →</span></td>
    </tr>`;
  };

  M.innerHTML=`
    <div class="head">
      <div>
        <div class="crumb"><a href="#/android">Android</a> › ${esc(r.name)}</div>
        <h1>${esc(r.name)}</h1>
        <div class="sub">${esc(r.role)} · ${r.n_devices} device${r.n_devices!==1?"s":""}  · ${r.total} apps${fusionWeights(r.fusion_weights)}</div>
      </div>
      <div style="display:flex;gap:8px;align-items:center">
        ${riskBadge(r.risk_level)}
        <button class="btn primary" onclick="showUploadModal('${esc(r.id)}')" title="Add apps manually">＋ Add apps</button>
      </div>
    </div>
    ${modelBanner(r)}
    <div class="tiles">
      <div class="tile ${r.malicious>0?"act":""}">
        <div class="l">Malicious</div>
        <div class="v" style="color:${r.malicious>0?"var(--crittx)":"var(--goodtx)"}">${r.malicious}</div>
        <div class="d">of ${r.total} apps</div>
      </div>
      <div class="tile"><div class="l">Benign</div><div class="v" style="color:var(--goodtx)">${r.benign}</div><div class="d">clean apps</div></div>
      ${classTiles(r.apps)}
    </div>
    ${r.malicious>0
      ? `<div class="banner" role="alert" style="border-color:color-mix(in srgb,var(--crit) 55%,var(--line));background:color-mix(in srgb,var(--crit) 8%,var(--surface))">
           <b>⚠</b><span><b>${r.malicious} malicious app${r.malicious!==1?"s":""}</b> detected. Click any row for 3-modality breakdown and analyst actions.</span>
         </div>`
      : `<div class="banner" role="status" style="border-color:color-mix(in srgb,var(--good) 55%,var(--line));background:color-mix(in srgb,var(--good) 8%,var(--surface))">
           <b>✅</b><span>All ${r.total} apps are clean on ${esc(r.name)}'s devices.</span>
         </div>`}
    <div class="card">
      <h2>App inventory — ${r.total} apps</h2>
      <p class="desc">Click any row to see the full 3-modality breakdown and analyst options.</p>
      <div style="overflow-x:auto"><table>
        <thead><tr>
          <th>App package</th><th>Final verdict</th><th>Confidence</th>
          <th>Modality signals</th><th>Status</th><th>Action</th><th></th>
        </tr></thead>
        <tbody>${r.apps.map(appRow).join("")}</tbody>
      </table></div>
    </div>

    <!-- Upload modal (hidden by default) -->
    <div id="upload-modal" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:100;align-items:center;justify-content:center">
      <div style="background:var(--surface);border:1px solid var(--line);border-radius:var(--r2);padding:24px;max-width:640px;width:95%;max-height:90vh;overflow-y:auto;box-shadow:0 8px 32px rgba(0,0,0,.25)">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px">
          <h2 style="margin:0">Add apps for ${esc(r.name)}</h2>
          <button class="btn" onclick="closeUploadModal()">✕ Close</button>
        </div>
        <p class="small mut" style="margin:0 0 12px">
          Paste a JSON array of app entries. Each entry needs an <code>"app"</code> (package name)
          and optionally <code>"features"</code> (dict of permission → value or 400-element array).
          Missing fields are auto-generated.
        </p>
        <div style="margin-bottom:8px">
          <b class="small">Load test data</b>
          <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:6px">
            <button class="btn" onclick="loadTestData('all')">📋 All 5 test apps</button>
            <button class="btn" onclick="loadTestData('benign')">✅ Benign only</button>
            <button class="btn" onclick="loadTestData('malicious')">🔴 Malicious only</button>
          </div>
        </div>
        <textarea id="upload-json" class="in" style="min-height:200px;font-family:monospace;font-size:12px;margin:12px 0" placeholder='[{"app":"com.example.app","features":{"permission.INTERNET":1,...}}]'></textarea>
        <div id="upload-result" style="margin-bottom:8px"></div>
        <div style="display:flex;gap:8px;justify-content:flex-end">
          <button class="btn" onclick="closeUploadModal()">Cancel</button>
          <button class="btn primary" onclick="submitUpload('${esc(r.id)}')">Upload &amp; scan</button>
        </div>
      </div>
    </div>
    ${HOW}`;
}

// ═══════════════════════════════════════════════════════════════════════════════
// VIEW 3 — App detail: 3-modality breakdown + analyst actions
// ═══════════════════════════════════════════════════════════════════════════════

async function androidAppPage(userId, appIdx, quiet=false) {
  const M=$("#main");
  if (!quiet) M.innerHTML=`<div class="head"><h1>App Details</h1></div>`+loading(6);
  let r;
  try { r=await api(`/api/android/user/${encodeURIComponent(userId)}/app/${appIdx}`); }
  catch(e) { if(!quiet) M.innerHTML=`<div class="head"><h1>App Details</h1></div>`+errorState(e,`androidAppPage()`); return; }

  const w = r.fusion_weights || [0.333,0.333,0.334];
  const pct = w.map(v=>Math.round(v*100));

  // 3-modality card
  function modalityCard(label, probs, verdict, weight_pct) {
    const best=max(probs), conf=probs[best];
    const lvl = verdict==="clean"?"good":verdict==="suspicious"?"crit":"warn";
    return `<div class="card" style="flex:1;min-width:200px">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
        <b>${label}</b>
        <span class="small mut">weight ${weight_pct}%</span>
      </div>
      ${modalityTag(verdict)}
      <div style="margin:10px 0 4px"><b class="small">${esc(best)}</b> ${confBar(conf, lvl, "60px")}</div>
      <div style="margin-top:8px">${probBars(probs, best)}</div>
    </div>`;
  }

  function max(probs) { return Object.keys(probs).reduce((a,b)=>probs[a]>probs[b]?a:b); }

  const mal = r.malicious;
  const agree = [r.tab_verdict,r.img_verdict,r.seq_verdict].filter(v=>v!=="clean").length;

  M.innerHTML=`
    <div class="head">
      <div>
        <div class="crumb">
          <a href="#/android">Android</a> ›
          <a href="#/android/user/${encodeURIComponent(userId)}">${esc(userId)}</a> ›
          ${esc(r.app)}
        </div>
        <h1 style="font-family:monospace;font-size:18px">${esc(r.app)}</h1>
        <div class="sub">App index ${appIdx} · 3-modality analysis${fusionWeights(r.fusion_weights)}</div>
      </div>
      ${mBadge(r.verdict, r.level)}
    </div>

    <!-- Summary banner -->
    ${mal
      ? `<div class="banner" role="alert" style="border-color:color-mix(in srgb,var(--crit) 55%,var(--line));background:color-mix(in srgb,var(--crit) 8%,var(--surface))">
           <b>⚠</b>
           <span>
             <b>${esc(r.verdict)}</b> detected with ${Math.round(r.confidence*100)}% confidence.
             ${agree}/3 modalities agree. ${r.action ? `Analyst action: <b>${esc(r.action)}</b>.` : "No analyst action yet."}
           </span>
         </div>`
      : `<div class="banner" role="status" style="border-color:color-mix(in srgb,var(--good) 55%,var(--line));background:color-mix(in srgb,var(--good) 8%,var(--surface))">
           <b>✅</b><span>All 3 modalities classify this app as <b>benign</b> (confidence ${Math.round(r.confidence*100)}%).</span>
         </div>`}

    <!-- 3 modality cards side by side -->
    <div class="row" style="gap:12px;margin-bottom:16px">
      ${modalityCard(MODALITY_LABELS.tab, r.tab_probs, r.tab_verdict, pct[0])}
      ${modalityCard(MODALITY_LABELS.img, r.img_probs, r.img_verdict, pct[1])}
      ${modalityCard(MODALITY_LABELS.seq, r.seq_probs, r.seq_verdict, pct[2])}
    </div>

    <!-- Fused result -->
    <div class="card">
      <h2>Fused verdict</h2>
      <p class="desc">Weighted average of the three modality distributions using the learned late-fusion weights.</p>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px">
        <div>
          <div style="margin-bottom:8px">${mBadge(r.verdict, r.level)} ${confBar(r.confidence, r.level, "100px")}</div>
          ${probBars(r.fused_probs, r.verdict)}
        </div>
        <div>
          <b class="small">Why this classification</b>
          ${r.why && r.why.length
            ? `<ul class="plain small" style="margin:6px 0">${r.why.map(w=>`<li>${esc(w)}</li>`).join("")}</ul>`
            : `<p class="small mut">No specific signals found — app appears benign.</p>`}
          ${r.active_permissions && r.active_permissions.length
            ? `<div style="margin-top:10px"><b class="small">Active permission / API indicators</b>
               <div style="margin-top:4px">${r.active_permissions.map(p=>`<span class="chip" style="margin:2px"><span class="sw" style="background:var(--ink3)"></span>${esc(p)}</span>`).join("")}</div></div>`
            : ""}
        </div>
      </div>
    </div>

    <!-- Analyst actions -->
    <div class="card">
      <h2>Analyst actions</h2>
      <p class="desc">Record your decision for this app. This is stored in the current session.</p>
      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px">
        <button class="btn ${r.action==="reviewed"?"primary":""}" onclick="takeAction('${esc(userId)}',${appIdx},'reviewed',this)">✔ Mark as reviewed</button>
        <button class="btn ${r.action==="quarantined"?"primary":""}" onclick="takeAction('${esc(userId)}',${appIdx},'quarantined',this)" style="${mal?"":"opacity:.5;pointer-events:none"}">🔒 Quarantine app</button>
        <button class="btn ${r.action==="dismissed"?"primary":""}" onclick="takeAction('${esc(userId)}',${appIdx},'dismissed',this)">✗ Dismiss alert</button>
      </div>
      ${r.action
        ? `<div class="note"><b>Current action:</b> ${actionBadge(r.action)}</div>`
        : `<div class="note mut small">No action recorded yet.</div>`}
    </div>

    <div style="margin-top:8px">
      <a href="#/android/user/${encodeURIComponent(userId)}" class="btn">← Go back</a>
    </div>
    ${HOW}`;
}

// ── analyst action POST ───────────────────────────────────────────────────────

async function takeAction(userId, appIdx, action, btn) {
  try {
    await fetch(`/api/android/user/${encodeURIComponent(userId)}/app/${appIdx}/action`,
      { method:"POST", headers:{"Content-Type":"application/json","X-CYBERIA-Token":TOKEN},
        body: JSON.stringify({action}) });
    // Re-render the page to reflect the new action
    androidAppPage(userId, appIdx, false);
  } catch(e) {
    alert("Action failed: " + e.message);
  }
}

// ── upload modal helpers ──────────────────────────────────────────────────────

// Embedded test data (mirrors data/test_upload_apps.json)
const TEST_APPS = [
  { app: "com.simple.calculator",
    features: { "permission.INTERNET":0,"permission.READ_PHONE_STATE":0,"permission.SEND_SMS":0,"permission.RECEIVE_SMS":0,"permission.READ_CONTACTS":0,"permission.WRITE_SMS":0,"permission.ACCESS_FINE_LOCATION":0,"permission.CAMERA":0,"permission.RECORD_AUDIO":0,"permission.BIND_DEVICE_ADMIN":0,"permission.INSTALL_PACKAGES":0,"permission.RECEIVE_BOOT_COMPLETED":0,"permission.SYSTEM_ALERT_WINDOW":0 } },
  { app: "com.freesms.sender",
    features: { "permission.SEND_SMS":3,"permission.RECEIVE_SMS":2,"permission.WRITE_SMS":2,"permission.READ_CONTACTS":2,"permission.READ_PHONE_STATE":3,"permission.READ_CALL_LOG":1,"permission.INTERNET":1,"permission.RECEIVE_BOOT_COMPLETED":1 } },
  { app: "io.secure.bankingapp",
    features: { "permission.BIND_DEVICE_ADMIN":3,"permission.SYSTEM_ALERT_WINDOW":2,"permission.RECEIVE_SMS":3,"permission.READ_PHONE_STATE":2,"permission.INTERNET":2,"permission.READ_CONTACTS":1,"permission.WRITE_SMS":1,"permission.ACCESS_FINE_LOCATION":1,"permission.CHANGE_NETWORK_STATE":1 } },
  { app: "net.boostmaster.pro",
    features: { "permission.RECEIVE_BOOT_COMPLETED":3,"permission.INSTALL_PACKAGES":3,"permission.GET_TASKS":2,"permission.MODIFY_PHONE_STATE":2,"permission.CHANGE_NETWORK_STATE":2,"permission.INTERNET":1,"permission.DELETE_PACKAGES":1,"permission.WRITE_EXTERNAL_STORAGE":1 } },
  { app: "org.flashlite.adware",
    features: { "permission.INTERNET":3,"permission.READ_EXTERNAL_STORAGE":2,"permission.WRITE_EXTERNAL_STORAGE":2,"permission.SYSTEM_ALERT_WINDOW":2,"permission.ACCESS_WIFI_STATE":2,"permission.RECEIVE_BOOT_COMPLETED":1,"permission.CHANGE_WIFI_STATE":1 } }
];

function showUploadModal(userId) {
  const m = document.getElementById("upload-modal");
  if (m) { m.style.display = "flex"; document.getElementById("upload-result").innerHTML = ""; }
}

function closeUploadModal() {
  const m = document.getElementById("upload-modal");
  if (m) m.style.display = "none";
}

function loadTestData(filter) {
  let apps;
  if (filter === "benign")    apps = [TEST_APPS[0]];
  else if (filter === "malicious") apps = TEST_APPS.slice(1);
  else apps = TEST_APPS;
  document.getElementById("upload-json").value = JSON.stringify(apps, null, 2);
  document.getElementById("upload-result").innerHTML = "";
}

async function submitUpload(userId) {
  const ta  = document.getElementById("upload-json");
  const res = document.getElementById("upload-result");
  res.innerHTML = `<span class="mut small">Uploading…</span>`;
  let entries;
  try {
    entries = JSON.parse(ta.value);
    if (!Array.isArray(entries)) entries = [entries];
  } catch(e) {
    res.innerHTML = `<span style="color:var(--crittx)">⚠ Invalid JSON: ${esc(e.message)}</span>`;
    return;
  }
  try {
    const r = await fetch(`/api/android/user/${encodeURIComponent(userId)}/upload`,
      { method:"POST", headers:{"Content-Type":"application/json","X-CYBERIA-Token":TOKEN},
        body: JSON.stringify(entries) });
    if (!r.ok) throw new Error((await r.json().catch(()=>({}))).detail || r.status);
    const data = await r.json();
    const lines = data.added.map(a =>
      `<li><code>${esc(a.app)}</code> → <b>${esc(a.verdict)}</b> (${Math.round(a.confidence*100)}%)</li>`
    ).join("");
    res.innerHTML = `<div style="color:var(--goodtx);margin-bottom:6px">✅ Added ${data.added.length} app${data.added.length!==1?"s":""}.</div>
      <ul class="plain small" style="margin:0">${lines}</ul>
      ${data.errors.length ? `<div style="color:var(--warntx);margin-top:6px">⚠ ${data.errors.length} error(s): ${data.errors.map(e=>esc(e.error)).join(", ")}</div>` : ""}`;
    // Reload the page after a short pause so the new apps appear
    setTimeout(() => { closeUploadModal(); androidUserPage(userId, false); }, 1500);
  } catch(e) {
    res.innerHTML = `<span style="color:var(--crittx)">Upload failed: ${esc(e.message)}</span>`;
  }
}

// ── router ────────────────────────────────────────────────────────────────────

function _androidRoute(arg) {
  if (!arg) return androidPage();
  // #/android/user/USR01/app/3
  const appMatch = arg.match(/^user\/([^/]+)\/app\/(\d+)$/);
  if (appMatch) return androidAppPage(decodeURIComponent(appMatch[1]), parseInt(appMatch[2]));
  // #/android/user/USR01
  const userMatch = arg.match(/^user\/(.+)$/);
  if (userMatch) return androidUserPage(decodeURIComponent(userMatch[1]));
  return androidPage();
}
