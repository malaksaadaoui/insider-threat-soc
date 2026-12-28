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
      <button class="btn primary" onclick="showAddUserModal()" title="Add a new user">➕ Add user</button>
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
      <div style="margin-bottom:12px">
        <input type="text" id="user-search" class="in" style="width:100%;padding:8px;max-width:400px" placeholder="🔍 Search by name, role, or risk profile...">
      </div>
      <div style="overflow-x:auto"><table>
        <thead><tr>
          <th>Name</th><th>Role</th><th class="n">Devices</th><th class="n">Apps</th>
          <th class="n">Malicious</th><th class="n">Benign</th><th>Risk profile</th><th class="n">Actions</th><th></th>
        </tr></thead>
        <tbody id="user-table-body">${r.users.map(userRow).join("")}</tbody>
      </table></div>
    </div>
    <script>
      document.getElementById("user-search").addEventListener("input", function(e) {
        const query = e.target.value.toLowerCase();
        const rows = document.querySelectorAll("#user-table-body tr");
        rows.forEach(row => {
          const text = row.textContent.toLowerCase();
          row.style.display = text.includes(query) ? "" : "none";
        });
      });
    </script>
    ${HOW}

    <!-- Add User Modal -->
    <div id="add-user-modal" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:100;align-items:center;justify-content:center">
      <div style="background:var(--surface);border:1px solid var(--line);border-radius:var(--r2);padding:24px;max-width:500px;width:95%;box-shadow:0 8px 32px rgba(0,0,0,.25)">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px">
          <h2 style="margin:0">Add new user</h2>
          <button class="btn" onclick="closeAddUserModal()">✕ Close</button>
        </div>
        <div style="display:grid;gap:12px;margin-bottom:16px">
          <div>
            <label class="small" style="font-weight:600;display:block;margin-bottom:4px">👤 Full name</label>
            <input type="text" id="user-name" class="in" style="width:100%;padding:8px" placeholder="e.g. Alice Chen">
          </div>
          <div>
            <label class="small" style="font-weight:600;display:block;margin-bottom:4px">💼 Role</label>
            <input type="text" id="user-role" class="in" style="width:100%;padding:8px" placeholder="e.g. SOC Analyst">
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">
          <!-- Devices & Apps -->
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px">
            <div>
              <label class="small" style="font-weight:600;display:block;margin-bottom:4px">📱 Devices</label>
              <input type="number" id="user-devices" class="in" style="width:100%;padding:8px" value="2" min="1" max="10">
            </div>
            <div>
              <label class="small" style="font-weight:600;display:block;margin-bottom:4px">📦 Apps</label>
              <input type="number" id="user-apps" class="in" style="width:100%;padding:8px" value="50" min="0" max="50">
            </div>
          </div>
            <div>
              <label class="small" style="font-weight:600;display:block;margin-bottom:4px">⚠️ Risk profile</label>
              <select id="user-risk" class="in" style="width:100%;padding:8px">
                <option value="clean">Clean (0 malicious)</option>
                <option value="low" selected>Low (1–2)</option>
                <option value="medium">Medium (3–4)</option>
                <option value="high">High (5–6)</option>
              </select>
            </div>
          </div>
        </div>
        <div id="add-user-result" style="margin-bottom:12px"></div>
        <div style="display:flex;gap:8px;justify-content:flex-end">
          <button class="btn" onclick="closeAddUserModal()">Cancel</button>
          <button class="btn primary" onclick="submitAddUser()">Add user</button>
        </div>
      </div>
    </div>`;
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
      <div style="margin-bottom:12px">
        <input type="text" id="app-search" class="in" style="width:100%;padding:8px;max-width:400px" placeholder="🔍 Search by app name, verdict, or modality...">
      </div>
      <div style="overflow-x:auto"><table>
        <thead><tr>
          <th>App package</th><th>Final verdict</th><th>Confidence</th>
          <th>Modality signals</th><th>Status</th><th>Action</th><th></th>
        </tr></thead>
        <tbody id="app-table-body">${r.apps.map(appRow).join("")}</tbody>
      </table></div>
    </div>
    <script>
      document.getElementById("app-search").addEventListener("input", function(e) {
        const query = e.target.value.toLowerCase();
        const rows = document.querySelectorAll("#app-table-body tr");
        rows.forEach(row => {
          const text = row.textContent.toLowerCase();
          row.style.display = text.includes(query) ? "" : "none";
        });
      });
    </script>

    <!-- Upload modal (hidden by default) -->
    <div id="upload-modal" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:100;align-items:center;justify-content:center">
      <div style="background:var(--surface);border:1px solid var(--line);border-radius:var(--r2);padding:24px;max-width:640px;width:95%;max-height:90vh;overflow-y:auto;box-shadow:0 8px 32px rgba(0,0,0,.25)">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px">
          <h2 style="margin:0">Add apps for ${esc(r.name)}</h2>
          <button class="btn" onclick="closeUploadModal()">✕ Close</button>
        </div>
        <p class="small mut" style="margin:0 0 12px">
          Upload a single app with any combination of modalities:
        </p>
        
        <div style="display:grid;grid-template-columns:1fr;gap:12px;margin-bottom:16px">
          <!-- App name -->
          <div>
            <label class="small" style="font-weight:600;display:block;margin-bottom:4px">📦 App package name</label>
            <input type="text" id="app-name" class="in" style="width:100%;padding:8px" placeholder="com.example.app">
          </div>
          
          <!-- Tabular upload -->
          <div>
            <label class="small" style="font-weight:600;display:block;margin-bottom:4px">📋 Tabular (CSV file)</label>
            <input type="file" id="tabular-file" accept=".csv" class="in" style="display:block;width:100%;padding:4px;margin-bottom:4px">
            <span class="small mut">Upload CSV file with 400 feature values</span>
          </div>
          
          <!-- Image upload -->
          <div>
            <label class="small" style="font-weight:600;display:block;margin-bottom:4px">🖼 DEX Image (PNG file)</label>
            <input type="file" id="image-file" accept=".png" class="in" style="display:block;width:100%;padding:4px;margin-bottom:4px">
            <span class="small mut">Upload PNG image from DEX rendering</span>
          </div>
          
          <!-- Sequence -->
          <div>
            <label class="small" style="font-weight:600;display:block;margin-bottom:4px">🔤 API Sequence</label>
            <input type="text" id="sequence-data" class="in" style="width:100%;padding:8px" placeholder="android.app.Activity onCreate onStart... (or leave empty)">
            <span class="small mut">API call string or space-separated method names</span>
          </div>
        </div>
        <div id="upload-result" style="margin-bottom:16px"></div>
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
    tabular: { "permission.INTERNET":0,"permission.READ_PHONE_STATE":0,"permission.SEND_SMS":0,"permission.RECEIVE_SMS":0,"permission.READ_CONTACTS":0,"permission.WRITE_SMS":0,"permission.ACCESS_FINE_LOCATION":0,"permission.CAMERA":0,"permission.RECORD_AUDIO":0,"permission.BIND_DEVICE_ADMIN":0,"permission.INSTALL_PACKAGES":0,"permission.RECEIVE_BOOT_COMPLETED":0,"permission.SYSTEM_ALERT_WINDOW":0 } },
  { app: "com.freesms.sender",
    tabular: { "permission.SEND_SMS":3,"permission.RECEIVE_SMS":2,"permission.WRITE_SMS":2,"permission.READ_CONTACTS":2,"permission.READ_PHONE_STATE":3,"permission.READ_CALL_LOG":1,"permission.INTERNET":1,"permission.RECEIVE_BOOT_COMPLETED":1 },
    image_hash: "sample_sms" },
  { app: "io.secure.bankingapp",
    tabular: { "permission.BIND_DEVICE_ADMIN":3,"permission.SYSTEM_ALERT_WINDOW":2,"permission.RECEIVE_SMS":3,"permission.READ_PHONE_STATE":2,"permission.INTERNET":2,"permission.READ_CONTACTS":1,"permission.WRITE_SMS":1,"permission.ACCESS_FINE_LOCATION":1,"permission.CHANGE_NETWORK_STATE":1 },
    image_hash: "sample_banking" },
  { app: "net.boostmaster.pro",
    sequence: "android.os.Binder onTransact android.app.ActivityManager getAppTasks android.content.pm.PackageManager getInstalledApplications" },
  { app: "org.flashlite.adware",
    tabular: { "permission.INTERNET":3,"permission.READ_EXTERNAL_STORAGE":2,"permission.WRITE_EXTERNAL_STORAGE":2,"permission.SYSTEM_ALERT_WINDOW":2,"permission.ACCESS_WIFI_STATE":2,"permission.RECEIVE_BOOT_COMPLETED":1,"permission.CHANGE_WIFI_STATE":1 },
    image_hash: "sample_adware",
    sequence: "android.app.Activity onCreate onStart onResume android.view.View draw" }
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
  const res = document.getElementById("upload-result");
  res.innerHTML = `<span class="mut small">Processing…</span>`;
  
  const appName = document.getElementById("app-name").value.trim();
  if (!appName) {
    res.innerHTML = `<span style="color:var(--crittx)">⚠ App package name is required</span>`;
    return;
  }
  
  const entry = { app: appName };
  
  // Parse tabular file
  const tabularFile = document.getElementById("tabular-file").files[0];
  if (tabularFile) {
    try {
      const text = await tabularFile.text();
      const values = text.trim().split(',').map(v => parseFloat(v.trim()) || 0);
      if (values.length > 0) {
        entry.tabular = values.length >= 400 ? values.slice(0, 400) : values;
      }
    } catch(e) {
      res.innerHTML = `<span style="color:var(--crittx)">⚠ Error reading CSV file: ${esc(e.message)}</span>`;
      return;
    }
  }
  
  // Parse image file
  const imageFile = document.getElementById("image-file").files[0];
  if (imageFile) {
    try {
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");
      const img = new Image();
      
      img.onload = async function() {
        canvas.width = img.width;
        canvas.height = img.height;
        ctx.drawImage(img, 0, 0);
        const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const data = imageData.data;
        
        // Extract RGB channels and compute 9 stats: mean/std/entropy per channel
        const stats = [];
        for (let c = 0; c < 3; c++) {
          const channel = [];
          for (let i = c; i < data.length; i += 4) {
            channel.push(data[i] / 255.0);
          }
          
          // Mean
          const mean = channel.reduce((a, b) => a + b, 0) / channel.length;
          stats.push(parseFloat(mean.toFixed(4)));
          
          // Std dev
          const variance = channel.reduce((a, x) => a + Math.pow(x - mean, 2), 0) / channel.length;
          const std = Math.sqrt(variance);
          stats.push(parseFloat(std.toFixed(4)));
          
          // Entropy
          const hist = new Array(256).fill(0);
          for (const val of channel) {
            hist[Math.floor(val * 255)]++;
          }
          let entropy = 0;
          for (const count of hist) {
            if (count > 0) {
              const p = count / channel.length;
              entropy -= p * Math.log2(p);
            }
          }
          stats.push(parseFloat(entropy.toFixed(4)));
        }
        
        entry.image = stats;
        
        // Send entry now that image is processed
        await sendUpload(userId, entry, res);
      };
      
      img.onerror = () => {
        res.innerHTML = `<span style="color:var(--crittx)">⚠ Failed to load image file</span>`;
      };
      
      img.src = URL.createObjectURL(imageFile);
      return;
    } catch(e) {
      res.innerHTML = `<span style="color:var(--crittx)">⚠ Error processing image: ${esc(e.message)}</span>`;
      return;
    }
  }
  
  // Parse sequence
  const sequenceText = document.getElementById("sequence-data").value.trim();
  if (sequenceText) {
    entry.sequence = sequenceText;
  }
  
  // Send to backend
  await sendUpload(userId, entry, res);
}

async function sendUpload(userId, entry, res) {
  try {
    const r = await fetch(`/api/android/user/${encodeURIComponent(userId)}/upload`,
      { method:"POST", headers:{"Content-Type":"application/json","X-CYBERIA-Token":TOKEN},
        body: JSON.stringify([entry]) });
    if (!r.ok) throw new Error((await r.json().catch(()=>({}))).detail || r.status);
    const data = await r.json();
    if (data.added.length > 0) {
      const a = data.added[0];
      res.innerHTML = `<div style="color:var(--goodtx);margin-bottom:6px">✅ Added app successfully.</div>
        <div class="small" style="margin:4px 0"><b>${esc(a.app)}</b> → <b>${esc(a.verdict)}</b> (${Math.round(a.confidence*100)}%)</div>
        <div class="small mut">Model: ${a.model_used} | Provided: ${a.modalities_provided.join(', ')} | Simulated: ${a.modalities_simulated.join(', ')}</div>`;
      // Reload the page after a short pause so the new app appears
      setTimeout(() => { closeUploadModal(); androidUserPage(userId, false); }, 1500);
    } else if (data.errors.length > 0) {
      res.innerHTML = `<span style="color:var(--crittx)">⚠ Error: ${esc(data.errors[0].error)}</span>`;
    }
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

// ═══════════════════════════════════════════════════════════════════════════════
// Add User Modal
// ═══════════════════════════════════════════════════════════════════════════════

function showAddUserModal() {
  const m = document.getElementById("add-user-modal");
  if (!m) return;
  m.style.display = "flex";
  document.getElementById("add-user-result").innerHTML = "";
  // Clear inputs
  document.getElementById("user-name").value = "";
  document.getElementById("user-role").value = "";
  document.getElementById("user-devices").value = "2";
  document.getElementById("user-risk").value = "low";
}

function closeAddUserModal() {
  const m = document.getElementById("add-user-modal");
  if (m) m.style.display = "none";
}

async function submitAddUser() {
  const name = document.getElementById("user-name").value.trim();
  const role = document.getElementById("user-role").value.trim();
  const devices = parseInt(document.getElementById("user-devices").value) || 2;
  const apps = parseInt(document.getElementById("user-apps").value) || 50;
  const riskProfile = document.getElementById("user-risk").value;
  const res = document.getElementById("add-user-result");
  
  if (!name || !role) {
    res.innerHTML = `<span style="color:var(--crittx)">⚠ Name and role are required</span>`;
    return;
  }
  
  res.innerHTML = `<span class="mut small">Adding user…</span>`;
  
  try {
    const r = await fetch("/api/android/add-user",
      { method:"POST", headers:{"Content-Type":"application/json","X-CYBERIA-Token":TOKEN},
        body: JSON.stringify({ name, role, n_devices: devices, risk_profile: riskProfile, n_apps: apps }) });
    if (!r.ok) throw new Error((await r.json().catch(()=>({}))).detail || r.status);
    const data = await r.json();
    res.innerHTML = `<div style="color:var(--goodtx)">✅ Added user <b>${esc(data.id)} — ${esc(name)}</b> with ${data.total_apps} app${data.total_apps!==1?"s":""}.</div>`;
    setTimeout(() => { closeAddUserModal(); androidPage(false); }, 1500);
  } catch(e) {
    res.innerHTML = `<span style="color:var(--crittx)">Error: ${esc(e.message)}</span>`;
  }
}
