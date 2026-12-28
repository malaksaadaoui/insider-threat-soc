"use strict";
// Data: can the case list be trusted today? Collection per employee and source, machines' heartbeats, live scoring,
// and the live feed (what the Data Agent is sending now, with its live score).

let DATA_TAB = "status", LIVE_U = "", LIVE_RED = false;
const stCell = v => v === "collected" ? `<span class="st ok" title="collected">✓</span>` : v === "silent" ? `<span class="st warn" title="silent: quiet for longer than ever before">●</span>` : `<span class="st bad" title="not collected">✗</span>`;
const SRC_COLS = ["logon", "email", "USB device", "file", "web"];

async function dataPage(){
  const M = $("#main");
  M.innerHTML = `<div class="head"><div><h1>Data</h1><div class="sub">Is the activity arriving? Missing data is a collection problem, never behaviour.</div></div>
    <div class="seg" style="margin-left:auto" role="group">${[["status", "Collection"], ["live", "Live feed"]].map(([k, t]) => `<button data-tab="${k}" class="${DATA_TAB === k ? "on" : ""}">${t}</button>`).join("")}</div></div><div id="dt">${loading(6)}</div>`;
  M.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => { DATA_TAB = b.dataset.tab; dataPage() });
  if(DATA_TAB === "live"){ livePanel(true); TIMER = setInterval(() => livePanel(false), 15000); return }
  let c; try { c = await api("/api/collection") } catch(e){ $("#dt").innerHTML = errorState(e, "route()"); return }
  const ag = c.agent || {};
  $("#dt").innerHTML = `<div class="tiles">
    <div class="tile"><div class="l">Behavior Agent</div><div class="v" style="font-size:18px">${ag.running ? `<span class="st ok">● running</span>` : `<span class="st bad">● stopped</span>`}</div><div class="d">${ag.running ? `live scoring every minute` : `start: <code>uv run python -m behavior_agent.service</code>`}</div></div>
    <div class="tile"><div class="l">Final scores through</div><div class="v" style="font-size:18px">${esc(c.through)}</div><div class="d">night close at 00:30</div></div>
    ${c.hosts.map(h => `<div class="tile"><div class="l">Data Agent · ${esc(h.host)}</div><div class="v" style="font-size:18px">${h.age_min <= 15 ? `<span class="st ok">● sending</span>` : `<span class="st bad">● silent</span>`}</div><div class="d">last heartbeat ${esc(h.last_seen)}${h.dropped ? ` · ${h.dropped} dropped` : ""}</div></div>`).join("")}
   </div>
   <div class="card"><h2>All employees</h2><div class="desc">✓ collected · <span class="st warn">●</span> silent (quiet for longer than ever before) · <span class="st bad">✗</span> not collected</div>
    <div style="overflow-x:auto"><table><thead><tr><th>Employee</th>${SRC_COLS.map(s => `<th style="text-align:center">${esc(s)}</th>`).join("")}<th>Last activity</th><th class="n" title="highest risk in the last 14 days · risk now">Risk (peak · now)</th><th>Status</th><th>Scoring</th><th>Problem</th></tr></thead><tbody>
    ${c.employees.map(e => `<tr class="click" onclick="location.hash='#/case/${encodeURIComponent(e.user)}'"><td><b>${esc(e.user)}</b></td>
      ${SRC_COLS.map(s => `<td style="text-align:center">${stCell(e.sources[s])}</td>`).join("")}<td class="num small">${esc(e.last_activity || "—")}</td>
      <td class="n" style="white-space:nowrap">${e.risk_peak != null ? `${riskTag(e.risk_peak)} <span class="small mut">${e.risk_now}</span>` : "—"}</td>
      <td>${{suspicious: `<span class="badge lv-crit"><i></i>Suspicious</span>`, review: `<span class="badge lv-warn" title="risk peak above 80, but no lasting pattern confirmed by the Behavior Agent"><i></i>To review</span>`,
             normal: `<span class="small mut">normal</span>`}[e.risk_status] || ""}</td>
      <td class="small">${e.status === "learning" ? `<span class="badge">Learning</span>` : `<span class="badge lv-good"><i></i>Scored</span>`}</td>
      <td class="small">${esc(e.problem || "")}</td></tr>`).join("")}</tbody></table></div>
    <div class="small mut" style="margin-top:8px"><b>Suspicious</b> = risk above 80 in the last 14 days <i>and</i> a lasting pattern confirmed by the Behavior Agent (listed on Cases, analysed by the AI). <b>To review</b> = a risk peak above 80 without a lasting pattern: usually ordinary activity, sometimes a short attack; open the employee and ask the AI if needed. Learning = no personal card yet (own ordinary days must be at least 14 days old).</div></div>`;
}

// ---------------------------------------------------------------- live feed
const VERD = {alert: ["unusual", "crit"], normal: ["normal", "good"], "not scored": ["not scored (learning)", ""]};
const todayStr = () => new Date().toLocaleDateString("sv");
function verdBadge(sc, r){ if(!sc) return r.time.slice(0, 10) < todayStr() ? `<span class="mut small">scored at the night close</span>` : `<span class="mut small">next live pass</span>`;
  const [t, lv] = VERD[sc.verdict] || [sc.verdict, "warn"]; return `<span class="badge ${lv ? "lv-" + lv : ""}">${lv ? "<i></i>" : ""}${esc(t)}</span>` }

async function livePanel(first){
  if(!first && document.querySelector("#dt .note.open-ex")) return;            // an explanation is open: do not refresh under it
  let L; try { L = await api(`/api/live?limit=200${LIVE_U ? `&user=${encodeURIComponent(LIVE_U)}` : ""}`) }
  catch(e){ if(first) $("#dt").innerHTML = errorState(e, "route()"); return }
  if(location.hash !== "#/data" || DATA_TAB !== "live" || !$("#dt")) return;
  const rows = L.rows.filter(r => !LIVE_RED || r.score?.verdict === "alert"), lv = L.live || {};
  window._liveU = v => { LIVE_U = v; livePanel(false) }; window._liveRed = v => { LIVE_RED = v; livePanel(false) };
  $("#dt").innerHTML = `<div class="card"><div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:12px">
    <span class="small">Live scoring: <b>${lv.running ? (lv.busy ? "scoring…" : "running") : "stopped"}</b> · received today <b>${fmt(L.received_today)}</b></span>
    <label class="small">Employee <select onchange="_liveU(this.value)" style="font:inherit;padding:3px 6px;border:1px solid var(--line);border-radius:var(--r1);background:var(--surface);color:var(--ink)">
      <option value="">all</option>${L.users.map(u => `<option ${u === LIVE_U ? "selected" : ""}>${esc(u)}</option>`).join("")}</select></label>
    <label class="toggle"><input type="checkbox" ${LIVE_RED ? "checked" : ""} onchange="_liveRed(this.checked)"> only unusual events</label>
    <span class="small mut" style="margin-left:auto">${rows.length} shown · refreshes every 15 s</span></div>
   ${rows.length ? `<div style="overflow-x:auto"><table><thead><tr><th>Received</th><th>Time</th><th>Employee</th><th>Source</th><th>What happened</th><th>Verdict</th><th>Unusual for this person</th><th></th></tr></thead><tbody>
    ${rows.map(r => { const sc = r.score; return `<tr${sc?.verdict === "alert" ? ` style="background:color-mix(in srgb, var(--crit) 7%, transparent)"` : ""}>
      <td class="num small">${esc(r.received)}</td><td class="num small">${esc(r.time.slice(5, 16))}</td><td><a href="#/case/${encodeURIComponent(r.user)}"><b>${esc(r.user)}</b></a></td>
      <td>${sc ? srcChip(sc.module) : esc(r.source)}</td><td class="small">${esc(String(r.what).slice(0, 110))}</td><td>${verdBadge(sc, r)}</td><td class="small mut">${esc(featName(sc?.top_meaning || ""))}</td>
      <td>${sc?.verdict === "alert" ? `<button class="btn" onclick="this.closest('tr').nextElementSibling.querySelector('td').classList.add('open-ex');explainEvent(this,'${esc(sc.module)}','${esc(sc.event_id)}')">Explain</button>` : ""}</td></tr>
      <tr style="display:none"><td colspan="8" class="note"></td></tr>` }).join("")}</tbody></table></div>`
    : empty("No event here yet", "Start the Data Agent: <code>uv run python -m data_agent.run_agents --config config/config.json</code>")}</div>`;
}
