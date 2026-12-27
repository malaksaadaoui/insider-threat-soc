"use strict";
// Home: ONLY suspicious employees (risk engine score right now above the threshold, 80). Everyone else is on the Data
// page. For each one: the risk, why, and the Decision Agent's recommendation (awaiting your approval / approved ...).

const srcDot = m => `<span class="lg-dot" title="${esc(SRCN[m] || m)}" style="background:var(--src-${m});border-radius:2px;width:10px;height:10px;margin-right:3px"></span>`;

async function casesPage(quiet = false){
  const M = $("#main");
  if(!quiet) M.innerHTML = `<div class="head"><h1>Cases</h1></div>` + loading(6);
  let r; try { r = await api("/api/cases") } catch(e){ if(!quiet) M.innerHTML = `<div class="head"><h1>Cases</h1></div>` + errorState(e, "route()"); return }
  if(quiet && !(location.hash === "" || location.hash === "#/")) return;
  $("#through").textContent = `Scores through ${r.through}`;
  const n = r.counts.suspicious;
  const row = c => `<tr class="click" onclick="location.hash='#/case/${encodeURIComponent(c.user)}'">
      <td><b>${esc(c.user)}</b></td><td class="n">${riskTag(c.peak)}<div class="small mut" style="white-space:nowrap">${esc(nice(c.peak_at).slice(0, 10))}</div></td>
      <td class="n">${riskTag(c.risk)}</td><td>${labelTag(c.label, c.label_text)}</td>
      <td class="small">${esc(c.why)}${c.stages.length ? ` ${miniStages(c.stages)}` : ""}</td>
      <td style="white-space:nowrap">${c.sources.map(srcDot).join("")}</td>
      <td style="white-space:nowrap">${recState(c.rec, "sustained")}${c.watchlist ? ` <span class="badge" title="on the watchlist (approved action)">watchlist</span>` : ""}</td>
      <td><span class="btn">Open</span></td></tr>`;
  M.innerHTML = `<div class="head"><div><h1>Cases</h1><div class="sub">Suspicious employees only: risk above ${r.threshold} in the last ${r.peak_days} days <b>and</b> a lasting pattern confirmed by the Behavior Agent · scores through ${esc(r.through)}</div></div></div>
  ${n ? `<div class="banner" role="alert" style="border-color:color-mix(in srgb,var(--crit) 55%,var(--line));background:color-mix(in srgb,var(--crit) 8%,var(--surface))">
     <b>⚠</b><span><b>${n} suspicious employee${n > 1 ? "s" : ""}</b>: investigate, then approve or reject the AI's recommended actions.</span></div>` : ""}
  ${r.alerts.map(a => `<div class="banner" role="status"><b>⚠</b><span>${esc(a)}</span><a href="#/data" style="margin-left:auto">Data →</a></div>`).join("")}
  <div class="tiles">
   <div class="tile act"><div class="l">Suspicious</div><div class="v">${n}</div><div class="d">risk and Behavior Agent agree · of ${r.employees} employees</div></div>
   <div class="tile rev"><div class="l">Awaiting your approval</div><div class="v">${r.counts.awaiting_approval}</div><div class="d">AI recommendations${r.counts.not_analysed ? ` · ${r.counts.not_analysed} being analysed` : ""}</div></div>
   <div class="tile"><div class="l">Data problems</div><div class="v">${r.counts.data_problems}</div><div class="d"><a href="#/data">collection status</a></div></div>
  </div>
  <div class="card">
   ${n ? `<div style="overflow-x:auto"><table><thead><tr><th>Employee</th><th class="n" title="the highest risk in the last ${r.peak_days} days">Peak risk</th><th class="n" title="the risk right now (it fades when activity calms down)">Risk now</th><th>Pattern</th><th>Why</th><th>Sources</th><th>AI recommendation</th><th></th></tr></thead>
     <tbody>${r.cases.map(row).join("")}</tbody></table></div>`
     : empty("No suspicious employee right now", `Nobody has both a risk above ${r.threshold} in the last ${r.peak_days} days and a lasting pattern. Every employee, their collection and their activity are on the <a href="#/data">Data</a> page.`)}
   <div class="small mut" style="margin-top:10px">Risk (0–100, risk engine) comes from each employee's unusual activity compared with their own normal. <b>Peak risk</b> = its highest value in the last ${r.peak_days} days; <b>risk now</b> fades when the activity calms down. Suspicious = a peak above ${r.threshold} in these ${r.peak_days} days <b>and</b> a lasting pattern confirmed by the Behavior Agent (two independent signals); then the Decision Agent recommends actions. A high peak alone is marked <a href="#/data">"to review"</a> on the Data page. A case you closed comes back only with a new peak. Nothing runs before you approve.</div>
  </div>`;
  if(!quiet) TIMER = setInterval(() => casesPage(true), 60000);         // quiet refresh every minute
}
