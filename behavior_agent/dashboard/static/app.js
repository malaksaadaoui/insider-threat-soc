"use strict";
// CYBERIA SOC dashboard: shared helpers, AI widgets, router.
// Screens: cases.js (home), case.js (one employee), data.js (collection), lab.js (--demo only).

// ============================================================== helpers
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const SRC = ["authentication","email","device","file","http"];
const SRCN = {authentication:"Logon",email:"Email",device:"USB device",file:"File",http:"Web",volume:"Daily summary"};
const STAGES = ["access","preparation","collection","exfiltration"];
const fmt = (v, d=0) => v == null || Number.isNaN(v) ? "—" : Number(v).toLocaleString("en", {maximumFractionDigits:d, minimumFractionDigits:d});
const dayMs = 864e5, D = s => new Date(String(s).slice(0,10) + "T00:00:00Z").getTime();
const dstr = t => new Date(t).toISOString().slice(0,10);
const mmdd = t => new Date(t).toLocaleDateString("en", {month:"short", day:"numeric", timeZone:"UTC"});
const nice = s => String(s || "").replace("T", " ").slice(0, 16);
const truthOn = () => DEMO && $("#truth").checked;
const featName = t => String(t || "").replace(/ ?compared with the user's average of the previous 30 days/i, " (vs own 30-day average)");

// signed out (session expired, or signed out elsewhere): back to the sign-in page
const signedOut = r => { if(r.status === 401){ location.replace("/login"); throw new Error("signed out") } };
async function signOut(){ await fetch("/api/logout", {method:"POST"}).catch(() => {}); location.replace("/login") }
async function api(u){
  const r = await fetch(u, {cache:"no-store"}); signedOut(r);
  if(!r.ok){ let m = r.status; try{ m = (await r.json()).detail || m }catch(e){} throw new Error(m) }
  return r.json() }
// every action that changes something carries the dashboard's token (app.py refuses it otherwise)
async function apiPost(u){
  const r = await fetch(u, {method:"POST", headers:{"X-CYBERIA-Token": TOKEN}}); signedOut(r);
  if(!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.status);
  return r.json() }

const srcChip = m => `<span class="chip"><span class="sw" style="background:var(--src-${SRC.includes(m) ? m : "file"})"></span>${esc(SRCN[m] || m)}</span>`;
const miniStages = st => `<span class="mini-st" title="${esc((st||[]).join(" → ") || "no stage")}">${STAGES.map(s => `<span class="${(st||[]).includes(s) ? "on" : ""}"></span>`).join("")}</span>`;
const labelTag = (k, t) => `<span class="label ${k}" title="${k === "sustained" ? "The Behavior Agent confirms a lasting pattern (suspicious period open)" : "Risk engine only: a burst of unusual events, no lasting pattern confirmed"}"><i></i>${esc(t || (k === "sustained" ? "Sustained pattern" : "Short burst"))}</span>`;
const PRIO = {P1: ["crit", "act now"], P2: ["serious", "today"], P3: ["warn", "this week"], P4: ["good", "no action needed"]};
const prioTag = (p, big) => p && PRIO[p] ? `<span class="badge lv-${PRIO[p][0]}" style="${big ? "font-size:14px;padding:3px 12px" : ""}" title="AI recommendation: ${PRIO[p][1]}"><i></i>${p}${big ? " · " + PRIO[p][1] : ""}</span>` : `<span class="mut small">—</span>`;
// where a case's AI recommendation stands
function recState(r, label){
  const onRequest = `<span class="mut small" title="Short bursts are analysed only when you ask, on the case page">on request only</span>`;
  if(!r || r.status === "withdrawn") return label === "sustained" ? `<span class="mut small">not analysed yet</span>` : onRequest;
  if(r.status === "info") return `${prioTag(r.priority)} <span class="small mut">nothing to approve</span>`;
  if(r.status === "failed") return `<span class="small lv-crit">AI analysis failed</span>`;
  if(!r.up_to_date && r.status === "pending") return `<span class="mut small">outdated: re-analysis queued</span>`;
  const st = {pending: `<b class="small" style="color:var(--serioustx)">awaiting your approval</b>`, approved: `<span class="small" style="color:var(--goodtx)">approved</span>`,
              rejected: `<span class="small mut">rejected</span>`, superseded: `<span class="small mut">superseded</span>`}[r.status] || esc(r.status);
  return `${prioTag(r.priority)} ${st}${!r.up_to_date && r.status !== "pending" ? ` <span class="mut small">(case changed since)</span>` : ""}`;
}
const riskTag = n => n == null ? `<span class="mut small">—</span>` : `<span class="risk ${n >= 90 ? "hi" : n >= 45 ? "mid" : "lo"}" title="Risk engine score now (0–100; 90 opens an incident). Not a probability of an attack.">${n}</span>`;
function loading(n=3){ return `<div class="card"><div class="skel" style="height:22px;width:40%;margin-bottom:12px"></div>${Array.from({length:n}, () => `<div class="skel" style="height:14px;margin:8px 0"></div>`).join("")}</div>` }
function errorState(e, retry){ return `<div class="card state" role="alert"><b>Could not load this view</b>${esc(e.message || e)}<br><br>
  ${/no pipeline results|risk.db|503/.test(String(e.message)) ? `No results yet: run <code>uv run python -m behavior_agent.pipeline run</code>.<br><br>` : ""}
  <button class="btn" onclick="${retry}">Try again</button></div>` }
const empty = (title, body) => `<div class="state"><b>${esc(title)}</b>${body}</div>`;

// tooltip
const tip = $("#tip");
function showTip(ev, html){ tip.innerHTML = html; tip.style.display = "block"; const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14; if(x + w > innerWidth - 8) x = ev.clientX - w - 14; if(y + h > innerHeight - 8) y = ev.clientY - h - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px" }
const hideTip = () => tip.style.display = "none";
const tr = (k, v) => `<div class="r"><span>${k}</span><span>${v}</span></div>`;

// ============================================================== the AI's reading (hypotheses only: it scores and decides nothing)
const ML_LV = {"new employee or little history": "good", "ordinary activity that looks unusual": "good", "a change worth checking": "warn", "could be malicious": "crit"};
const mlBadge = m => m ? `<span class="badge lv-${ML_LV[m] || "warn"}"><i></i>${esc(m)}</span>` : `<span class="mut small">not investigated yet</span>`;
const splitList = v => (v || []).flatMap(o => String(o).split('","').map(t => t.replace(/^"+|"+$/g, "").trim())).filter(Boolean);
const list = v => `<ul class="plain small">${splitList(v).map(o => `<li>${esc(o)}</li>`).join("") || "<li class='mut'>none</li>"}</ul>`;

function findingHtml(x){
  if(!x) return `<div class="mut">Not investigated yet.</div>`;
  return `<div style="margin-bottom:4px">Most likely: ${mlBadge(x.most_likely)}</div><p class="ai-big">${esc(x.summary)}</p>
   <div class="row"><div><b class="small">What to check next</b>${list(x.next_steps)}</div>
    <div><b class="small">Possible explanations</b><ul class="plain small">${(x.hypotheses || []).map(h => `<li>${h.innocent ? `<span class="badge lv-good"><i></i>innocent</span>` : `<span class="badge lv-crit"><i></i>needs a look</span>`} ${esc(h.hypothesis)}</li>`).join("")}</ul></div></div>
   <details style="margin-top:6px"><summary class="small">Facts, links between events, comparison with normal</summary>
    <div class="row"><div><b class="small">Observed (facts)</b>${list(x.observations)}</div><div><b class="small">How the events are linked</b>${list(x.relationships)}</div></div>
    <p class="small"><b>Compared with normal:</b> ${esc(x.compared_with_normal || "")}</p></details>
   <div class="small mut" style="margin-top:6px">A hypothesis written by the AI (${esc(x.source || "")}) and checked by code: it changes no risk and decides nothing. ${esc(nice(x.written))}</div>`;
}

async function explainEvent(btn, m, id){
  const row = btn.closest("tr").nextElementSibling, box = row.querySelector("td");
  row.style.display = ""; box.innerHTML = `<span class="mut">The AI is reading this event…</span>`;
  let x; try { x = await api(`/api/event/${m}/${encodeURIComponent(id)}/explain`) }
  catch(e){ box.innerHTML = `<span class="lv-crit">Could not reach the AI: ${esc(e.message)}</span>`; return }
  if(x.status !== "explained"){ box.innerHTML = `<span class="lv-crit">No explanation this time (${esc(x.error || x.status)}).</span>`; return }
  box.innerHTML = `<div style="margin-bottom:6px">Most likely: ${mlBadge(x.most_likely)}</div><div>${esc(x.in_plain_words)}</div><div class="small" style="margin-top:4px"><b>Why:</b> ${esc(x.why)}</div>
   <ul class="plain small">${(x.possible_explanations || []).map(p => `<li>${p.innocent ? "innocent:" : "needs a look:"} ${esc(p.explanation)}</li>`).join("")}</ul>
   ${(x.what_to_check || []).length ? `<b class="small">What to check</b>${list(x.what_to_check)}` : ""}<div class="small mut">A hypothesis from the AI (${esc(x.source)}): it changes no score and decides nothing.</div>`;
}

// ============================================================== theme
function setTheme(t){ localStorage.setItem("theme", t); const dark = t === "dark" || (t === "auto" && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light"; document.querySelectorAll(".seg [data-t]").forEach(b => b.classList.toggle("on", b.dataset.t === t)); route() }

// ============================================================== router
let TIMER = null;
function route(){
  clearInterval(TIMER); TIMER = null; hideTip();
  const h = location.hash.slice(1) || "/", [, page, arg] = h.split("/");
  const nav = page === "case" || !page ? "cases" : page;
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("on", a.dataset.r === nav));
  if(page === "user" && arg){ location.replace("#/case/" + arg); return }           // old links
  if(page === "case" && arg) return casePage(decodeURIComponent(arg));
  if(page === "data") return dataPage();
  if(page === "lab" && DEMO) return labPage();
  return casesPage();
}
async function navCount(){ try { const r = await api("/api/cases"), b = $("#nav-n"), n = r.cases.length;
  b.textContent = n || ""; b.style.display = n ? "inline-flex" : "none"; b.title = `${r.counts.suspicious} suspicious (risk above ${r.threshold} in the last ${r.peak_days} days) · ${r.counts.awaiting_approval} awaiting your approval` } catch(e){} }

// Phish360 integration: is the Streamlit dashboard's API (port 8000) reachable?
async function phishStatus(){
  try{
    const r = await api("/api/phish-status");
    const b = $("#nav-phish-st");
    b.textContent = r.online ? "online" : "offline";
    b.className = "badge " + (r.online ? "lv-good" : "lv-crit");
    b.style.display = "inline-flex";
    $("#nav-phish").title = r.online
      ? "Phish360 — phishing detection dashboard (opens in a new tab)"
      : "Phish360 dashboard — backend offline. Start it: python phish/start_backend.py, then streamlit run phish/dashboard/app.py";
  }catch(e){}
}

function start(){
  api("/api/me").then(m => { if(m.user){ $("#who-n").textContent = m.display || m.user; $("#who").style.display = "flex" } }).catch(() => {});
  if(DEMO){ $("#nav-lab").style.display = ""; $("#truth-box").style.display = "";
    $("#truth").checked = localStorage.getItem("truth") === "1";
    $("#truth").onchange = () => { localStorage.setItem("truth", $("#truth").checked ? "1" : "0"); route() } }
  document.querySelectorAll(".seg [data-t]").forEach(b => b.onclick = () => setTheme(b.dataset.t));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => localStorage.getItem("theme") === "auto" && setTheme("auto"));
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(route, 200) });
  addEventListener("hashchange", route);
  setTheme(localStorage.getItem("theme") || "auto");
  navCount(); setInterval(navCount, 60000);
  phishStatus(); setInterval(phishStatus, 60000);
}
