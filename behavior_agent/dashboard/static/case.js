"use strict";
// One employee's case: what the AI found, the stages, the timeline, the evidence, and the decision (close with a verdict).

let RANGE = 90, CASE = null;

function stageRow(p){
  return `<div class="stages">${STAGES.map(st => { const x = (p?.stages || []).find(s => s.stage === st);
    return `<div class="stg ${x ? "on" : "off"}"><span class="dot"></span><b>${st[0].toUpperCase() + st.slice(1)}</b>${x ? `${x.evidence} unusual event${x.evidence > 1 ? "s" : ""}<br>first ${esc(nice(x.first_seen))}` : "not seen"}</div>` }).join("")}</div>`;
}

function habitsHtml(h, ds){
  const src = Object.entries(ds.sources || {});
  return `<div class="row"><div><dl class="kv">
     <dt>Usual hours</dt><dd>${h.usual_start_of_activity ? `${esc(h.usual_start_of_activity)} – ${esc(h.usual_end_of_activity)}` : "not known yet"}</dd>
     <dt>Computers</dt><dd>${(h.computers_used || []).map(c => esc(c.pc)).join(", ") || "—"}</dd>
     <dt>Usual sites</dt><dd class="small">${(h.websites_visited_most_days || []).slice(0, 8).map(esc).join(", ") || "—"}</dd>
     <dt>Described from</dt><dd class="small">${h.clean_days_described ? `${h.clean_days_described} ordinary days (${esc(h.from)} → ${esc(h.to)})` : "no ordinary day yet"}</dd></dl></div>
    <div><table><thead><tr><th>Source</th><th>Collection</th><th>Last day</th></tr></thead><tbody>
     ${src.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${v.status === "collected" ? `<span class="st ok">✓ collected</span>` : v.status === "silent" ? `<span class="st warn">● silent</span>` : `<span class="st bad">✗ not collected</span>`}</td><td class="num small">${esc(v.last_day || "—")}</td></tr>`).join("") || `<tr><td colspan="3" class="mut small">no data</td></tr>`}
    </tbody></table><div class="small mut" style="margin-top:4px">Missing data is a collection problem, never behaviour.</div></div></div>`;
}

function closeForm(C){
  return `<div class="card" id="close-card" style="display:none"><h2>Close the case</h2>
   <div class="desc">Your decision on everything open for ${esc(C.user)} (${C.case.incidents.length} incident${C.case.incidents.length > 1 ? "s" : ""}). The evidence is kept; it stops counting in the risk. New unusual activity opens a new case.</div>
   <div class="verdicts">${Object.entries(C.verdicts).map(([k, t]) => `<label><input type="radio" name="verdict" value="${k}"><span><b>${esc(t)}</b><br><span class="small mut">${
      {threat: "a real insider action", benign: "unusual but explained (travel, new project…)", false_positive: "nothing unusual happened", watch: "not sure yet: close, a new case will reopen if it goes on"}[k] || ""}</span></span></label>`).join("")}</div>
   <textarea class="in" id="close-note" rows="2" placeholder="What did you find? (for example: confirmed with the manager, project deadline)"></textarea>
   <div style="display:flex;gap:8px;margin-top:8px"><button class="btn primary" onclick="_closeCase()">Close the case</button><button class="btn" onclick="$('#close-card').style.display='none'">Cancel</button>
   <span class="small lv-crit" id="close-err"></span></div></div>`;
}

// The Decision Agent's recommendation (the AI proposes, Python validated it, YOU approve or reject) and what the
// Response Agent did with the approved actions.
const KIND = {observe: ["observe", "good"], human: ["a person acts", ""], contain: ["contain · reversible", "warn"], strong: ["strong", "crit"]};
const kindTag = k => `<span class="badge ${KIND[k][1] ? "lv-" + KIND[k][1] : ""}">${KIND[k][1] ? "<i></i>" : ""}${KIND[k][0]}</span>`;
const RESULT = {done: ["done", "good"], task: ["task for a person", ""], dry_run: ["dry-run (nothing changed)", "warn"], failed: ["failed", "crit"], approved: ["waiting to run", ""]};
function resultHtml(a){
  const r = a.result || {}, [t, lv] = RESULT[a.status] || [a.status, ""];
  const detail = r.would_run ? `would run: <code>${esc(r.would_run)}</code><br><span class="mut">rollback: <code>${esc(r.rollback)}</code></span>`
    : r.folder ? `saved in <code>${esc(r.folder)}</code> · ${r.evidence_rows} evidence rows, ${r.raw_events} raw events, SHA-256 recorded`
    : r.recorded_in ? `recorded in <code>${esc(r.recorded_in)}</code> (${esc(r.note)})` : r.watchlist ? esc(r.note) : r.error ? `<span class="lv-crit">${esc(r.error)}</span>` : "";
  return `<tr><td class="small"><b>${esc(a.action)}</b> <span class="mut">${esc(a.target || "")}</span></td><td>${kindTag(a.kind)}</td>
    <td><span class="badge ${lv ? "lv-" + lv : ""}">${lv ? "<i></i>" : ""}${esc(t)}</span></td><td class="small">${detail}</td></tr>`;
}
function recCard(R, label){
  const ask = (t) => `<button class="btn" onclick="_recommend()">${t}</button>`;
  const head = (extra) => `<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><h2>AI recommendation</h2>${extra || ""}<span style="flex:1"></span>`;
  if(!R || R.status === "withdrawn") return `<div class="card" id="rec">${head()}${ask("Ask the AI for a recommendation")}</div>
    <div class="desc" style="margin-top:6px">${label === "sustained" ? "Not analysed yet: the service analyses sustained patterns automatically. You can also ask now."
      : "Short burst: not analysed automatically (mostly ordinary activity). Ask the AI if you want a recommendation for this case."}</div></div>`;
  if(R.status === "failed") return `<div class="card" id="rec">${head(`<span class="badge lv-crit"><i></i>analysis failed</span>`)}${ask("Ask the AI again")}</div>
    <div class="small lv-crit" style="margin-top:6px">The AI gave no answer that passed the validation: ${esc(R.error || "")}</div></div>`;
  const live = R.status === "pending" && R.up_to_date;
  const meta = `${prioTag(R.priority, true)} <span class="small mut">confidence ${esc(R.confidence)} · ${esc(R.rec_id)} · ${esc(nice(R.written))} · ${esc(R.source || "")}</span>`;
  const state = R.status === "pending" ? (R.up_to_date ? `<span class="badge lv-serious"><i></i>awaiting your approval</span>` : `<span class="badge">outdated: the case changed</span>`)
    : R.status === "approved" ? `<span class="badge lv-good"><i></i>approved by ${esc(R.decided_by)} · ${esc(nice(R.decided_at))}</span>`
    : R.status === "rejected" ? `<span class="badge">rejected by ${esc(R.decided_by)} · ${esc(nice(R.decided_at))}</span>`
    : R.status === "info" ? `<span class="badge lv-good"><i></i>information · nothing to approve</span>` : `<span class="badge">${esc(R.status)}</span>`;
  return `<div class="card" id="rec">${head(meta + " " + state)}${R.status !== "approved" || !R.up_to_date ? ask(live ? "Ask again" : "Ask the AI again") : ""}</div>
   <p class="ai-big" style="margin-top:10px">${esc(R.summary)}</p>
   <div class="row"><div><b class="small">Why (facts from the case)</b>${list(R.rationale)}</div>
    <div><b class="small">Innocent explanation</b><p class="small" style="margin:4px 0">${esc(R.innocent_explanation)}</p><b class="small">What would change it</b>${list(R.what_would_change_it)}</div></div>
   ${R.status === "approved" ? `<b class="small">What the Response Agent did (approved actions only)</b><table style="margin-top:4px"><tbody>${(R.executed_actions || []).map(resultHtml).join("") || `<tr><td class="mut small">No action was approved.</td></tr>`}</tbody></table>
       ${R.decision_note ? `<div class="small" style="margin-top:6px"><b>Your note:</b> ${esc(R.decision_note)}</div>` : ""}`
   : `<b class="small">Proposed actions</b>${live ? `<span class="small mut"> · untick what you do not want, then approve</span>` : ""}
     <table style="margin-top:4px"><tbody>${R.actions.map(a => `<tr><td style="width:28px">${live ? `<input type="checkbox" class="rec-a" value="${esc(a.id)}" checked>` : ""}</td>
       <td class="small"><b>${esc(a.title)}</b> <span class="mut">→ ${esc(a.target)}</span><div class="mut">${esc(a.why)}</div></td><td style="white-space:nowrap">${kindTag(a.kind)}</td></tr>`).join("")}</tbody></table>
     ${R.status === "rejected" && R.decision_note ? `<div class="small" style="margin-top:6px"><b>Rejection note:</b> ${esc(R.decision_note)}</div>` : ""}
     ${live ? `<textarea class="in" id="rec-note" rows="2" style="margin-top:8px" placeholder="Note for the record (optional)"></textarea>
       <div style="display:flex;gap:8px;margin-top:8px;align-items:center"><button class="btn primary" onclick="_approve()">Approve selected actions</button><button class="btn" onclick="_reject()">Reject</button>
       <span class="small lv-crit" id="rec-err"></span></div>` : ""}`}
   <div class="small mut" style="margin-top:8px">The AI proposed this; Python checked it (actions from a fixed list, targets from this case only, no protected partner or account, proportionate to the priority). Nothing runs before you approve. Containment actions run as dry-run in this version: the exact command is recorded, nothing is changed.</div></div>`;
}

async function casePage(u){
  const M = $("#main"), top = `<div class="crumb"><a href="#/">Cases</a> /</div>`;
  M.innerHTML = top + `<div class="head"><h1>${esc(u)}</h1></div>` + loading(8);
  let C; try { C = CASE = await api(`/api/case/${encodeURIComponent(u)}`) } catch(e){ M.innerHTML = top + `<div class="head"><h1>${esc(u)}</h1></div>` + errorState(e, "route()"); return }
  const K = C.case, q = encodeURIComponent(C.user);
  window._ask = async () => { $("#ai").innerHTML = `<span class="mut">The AI is investigating… (this can take a minute)</span>`;
    try { await apiPost(`/api/case/${q}/investigate`) } catch(e){ $("#ai").innerHTML = `<span class="lv-crit">${esc(e.message)}</span>`; return } casePage(u) };
  window._recommend = async () => { $("#rec").innerHTML = `<h2>AI recommendation</h2><div class="mut" style="margin-top:8px">The AI is analysing the case… (up to a minute)</div>`;
    try { await apiPost(`/api/case/${q}/recommend`) } catch(e){ $("#rec").innerHTML = `<h2>AI recommendation</h2><div class="lv-crit">${esc(e.message)}</div>`; return } casePage(u) };
  window._approve = async () => { const ids = [...document.querySelectorAll(".rec-a:checked")].map(x => x.value), R = K.recommendation;
    if(!ids.length){ $("#rec-err").textContent = "Tick at least one action, or reject."; return }
    if(!confirm(`Approve ${ids.length} action(s) for ${C.user}? The Response Agent runs them now.`)) return;
    try { await apiPost(`/api/recommendation/${encodeURIComponent(R.rec_id)}/approve?actions=${ids.join(",")}&note=${encodeURIComponent($("#rec-note").value.trim())}`) }
    catch(e){ $("#rec-err").textContent = e.message; return } navCount(); casePage(u) };
  window._reject = async () => { const R = K.recommendation;
    try { await apiPost(`/api/recommendation/${encodeURIComponent(R.rec_id)}/reject?note=${encodeURIComponent($("#rec-note").value.trim())}`) }
    catch(e){ $("#rec-err").textContent = e.message; return } casePage(u) };
  window._closeCase = async () => { const v = document.querySelector("input[name=verdict]:checked")?.value, note = $("#close-note").value.trim();
    if(!v){ $("#close-err").textContent = "Choose a verdict."; return }
    try { await apiPost(`/api/case/${q}/close?verdict=${v}&note=${encodeURIComponent(note)}`) } catch(e){ $("#close-err").textContent = e.message; return }
    navCount(); location.hash = "#/" };
  const main = K && K.incidents.length ? K.incidents[K.incidents.length - 1].id : null;
  M.innerHTML = top + `<div class="head"><div><h1>${esc(C.user)}</h1><div class="sub">${C.origin === "simulated" ? "Simulated employee · " : ""}${K ? `open since ${esc(K.since)} · ${esc(K.why)}` : esc(C.status?.text || "no open case")}</div></div>
    <div style="margin-left:auto;display:flex;gap:8px;align-items:center">${K ? `${K.recommendation && K.recommendation.priority ? prioTag(K.recommendation.priority) : ""}${K.watchlist ? ` <span class="badge">watchlist</span>` : ""} ${labelTag(K.label, K.label_text)} <span class="small mut">Risk</span> ${riskTag(K.risk)}
      ${main ? `<a class="btn" href="/api/incident/${encodeURIComponent(main)}/excel" download title="Excel: summary, what the AI found, unusual events, all events of the period">⬇ Excel</a>
      <button class="btn primary" onclick="$('#close-card').style.display='';$('#close-card').scrollIntoView({behavior:'smooth'})">Close case</button>` : `<span class="small mut">no incident yet (opens at 90)</span>`}` : ""}</div></div>
  ${C.data_problem ? `<div class="note" style="margin-bottom:16px"><b>Collection:</b> ${esc(C.data_problem)}. Missing data is not behaviour.</div>` : ""}
  ${K && main ? closeForm(C) : ""}
  ${K ? recCard(K.recommendation, K.label) : ""}
  ${K ? `<div class="card"><div style="display:flex;align-items:center;gap:8px"><h2>What happened</h2><span class="small mut">the AI's reading of the case</span><span style="flex:1"></span>
     <button class="btn" onclick="_ask()">${C.finding ? "Re-run" : "Investigate"}</button></div>
     <div id="ai" style="margin-top:8px">${C.finding ? findingHtml(C.finding) : C.investigating ? `<div class="mut">Queued: the Behavior Agent investigates new and changed incidents automatically. You can also ask now.</div>` : `<div class="mut">Not investigated yet (older incident). Click "Investigate".</div>`}</div></div>` : ""}
  ${C.period ? `<div class="card"><h2>Stages of the sustained pattern</h2><div class="desc">${esc(C.period.start)} → ${esc(C.period.end)} (${C.period.days} days above their usual level). Read from the events the model found unusual; ${C.period.stages_in_order} of 4 appear in order.</div>${stageRow(C.period)}</div>` : ""}
  <div class="card"><div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:flex-start">
    <div><h2>Timeline</h2><div class="desc">Grey ticks are ordinary events; coloured marks are events the model found unusual for this person.</div></div>
    <div class="seg" role="group" aria-label="Time range">${[[30, "30 days"], [90, "90 days"], ["all", "All"]].map(([v, t]) => `<button data-range="${v}" class="${String(RANGE) === String(v) ? "on" : ""}">${t}</button>`).join("")}</div></div>
   <div class="legend"><span><span class="lg-dot" style="background:var(--warn);border-radius:2px"></span>Risk (highest of the day)</span><span><span class="lg-band"></span>Sustained pattern</span>${SRC.map(s => `<span><span class="lg-dot" style="background:var(--src-${s});border-radius:2px"></span>${SRCN[s]}</span>`).join("")}</div>
   ${C.timeline.events.length ? `<div class="chart" id="c-tl"></div>` : empty("No event yet", "")}</div>
  ${K ? `<div class="card"><div style="display:flex;align-items:center;gap:8px"><h2>Evidence</h2><span style="flex:1"></span>
     ${C.evidence.length > EV_TOP ? `<button class="btn" id="ev-all">Show all ${C.evidence.length}</button>` : ""}</div>
   <div class="desc" id="ev-desc"></div><div id="ev"></div></div>` : ""}
  <details class="card"><summary>Habits &amp; data</summary>${habitsHtml(C.habits || {}, C.data_status || {})}</details>
  ${K ? `<details class="card"><summary>Incidents in this case (${K.incidents.length})</summary><table><thead><tr><th>Incident</th><th>Opened</th><th>Why it opened</th></tr></thead><tbody>
    ${K.incidents.map(i => `<tr><td class="small">${esc(i.id)}</td><td class="num small">${esc(nice(i.opened_at))}</td><td class="small">${esc({A: "one very rare event", B: "unusual events built up over days", C: "linked unusual events from several sources", D: "sustained pattern (Behavior Agent)"}[i.trigger] || i.trigger)}</td></tr>`).join("")}</tbody></table></details>` : ""}
  ${C.closed_cases.length ? `<details class="card"><summary>Earlier decisions (${C.closed_cases.length})</summary><table><thead><tr><th>Closed</th><th>Verdict</th><th>By</th><th>Note</th></tr></thead><tbody>
    ${C.closed_cases.map(c => `<tr><td class="num small">${esc(nice(c.resolved_at))}</td><td>${c.verdict ? esc(C.verdicts[c.verdict] || c.verdict) : `<span class="mut small">no verdict</span>`}</td><td class="small">${esc(c.analyst || "—")}</td><td class="small">${esc(c.resolution || "")}</td></tr>`).join("")}</tbody></table></details>` : ""}`;
  M.querySelectorAll("[data-range]").forEach(b => b.onclick = () => { RANGE = b.dataset.range === "all" ? "all" : +b.dataset.range;
    M.querySelectorAll("[data-range]").forEach(x => x.classList.toggle("on", x === b)); caseTimeline($("#c-tl"), C.timeline, RANGE) });
  if(C.timeline.events.length) caseTimeline($("#c-tl"), C.timeline, RANGE);
  if(K){ evidence(C, false); const b = $("#ev-all"); if(b) b.onclick = () => { const all = b.dataset.all !== "1"; b.dataset.all = all ? "1" : "";
    b.textContent = all ? `Show the ${EV_TOP} most telling` : `Show all ${C.evidence.length}`; evidence(C, all) } }
}

// observed vs expected in plain words: no repeat of "what happened", the model's own measure said simply
function oeHtml(e){
  if(!e.observed) return "";
  const obs = e.observed === e.what || /this feature's value/.test(e.observed) ? "" : `<div>Observed: ${esc(e.observed)}</div>`;
  const m = /error on this input is ([\d.,]+)× its usual size/.exec(e.expected || "");
  const exp = m ? `<div class="mut">Far from their usual (×${fmt(parseFloat(m[1].replace(/,/g, "")))})</div>` : `<div class="mut">Expected: ${esc(e.expected)}</div>`;
  return obs + exp;
}

// The most telling events first: those on an attack stage of the sustained pattern, then the rarest; shown in time order.
const EV_TOP = 12;
function evidence(C, all){
  const rank = e => (e.stage ? 1e12 : 0) + (e.rarity_1_in || 0);
  const pick = all ? C.evidence : C.evidence.slice().sort((a, b) => rank(b) - rank(a)).slice(0, EV_TOP).sort((a, b) => a.at.localeCompare(b.at));
  $("#ev-desc").textContent = (all ? `All ${C.evidence.length} unusual events of this case` : `The ${pick.length} most telling of ${C.evidence_total} unusual events (attack stages first, then the rarest)`)
    + `, in time order. "Explain" asks the AI about one event.`;
  $("#ev").innerHTML = `<table style="table-layout:fixed"><colgroup><col style="width:128px"><col style="width:120px"><col><col style="width:32%"><col style="width:90px"></colgroup>
   <thead><tr><th>Time</th><th>Source</th><th>What happened</th><th>Unusual for this person</th><th></th></tr></thead><tbody>
   ${pick.map(e => `<tr><td class="num small" style="white-space:nowrap">${esc(nice(e.at))}</td><td>${srcChip(e.module)}</td>
     <td class="small" style="overflow-wrap:anywhere">${esc(String(e.what).slice(0, 160))}${e.stage ? ` <span class="badge" style="font-weight:500">${esc(e.stage)}</span>` : ""}${truthOn() && e.truth ? ` <span class="badge lv-crit"><i></i>${esc(e.truth)}</span>` : ""}</td>
     <td class="small" style="overflow-wrap:anywhere"><b>${esc(featName(e.unusual))}</b>${oeHtml(e)}</td>
     <td>${e.module !== "volume" ? `<button class="btn" onclick="explainEvent(this,'${esc(e.module)}','${esc(e.event_id)}')">Explain</button>` : ""}</td></tr>
     <tr style="display:none"><td colspan="5" class="note"></td></tr>`).join("") || `<tr><td colspan="5" class="mut small">No evidence.</td></tr>`}</tbody></table>`;
}
