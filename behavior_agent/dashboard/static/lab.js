"use strict";
// Lab (python -m behavior_agent.dashboard --demo): the research views, not part of the analyst's daily work.
// The three scores side by side, red events per day, and where the model and the Behavior Agent agree.

async function labPage(){
  const M = $("#main"); M.innerHTML = `<div class="head"><h1>Lab</h1></div>` + loading(6);
  let o, C; try { [o, C] = await Promise.all([api("/api/soc/overview"), api("/api/soc/compare")]) }
  catch(e){ M.innerHTML = `<div class="head"><h1>Lab</h1></div>` + errorState(e, "route()"); return }
  const a = C.agreement, days = C.points.length ? [C.points.reduce((m, p) => p.d < m ? p.d : m, "9"), C.points.reduce((m, p) => p.d > m ? p.d : m, "0")] : null;
  const flagged = C.users.filter(u => u.model_days.length || u.behavior_days.length);
  M.innerHTML = `<div class="head"><div><h1>Lab</h1><div class="sub">Demo and tuning views: the three scores side by side. Not used to decide on a case.</div></div></div>
  <div class="card"><h2>Employees: the three scores</h2><div class="desc">30-day peaks. Model = strongest single event; Behavior = behaviour over time; Risk = the risk engine now.</div>
   <table><thead><tr><th>Employee</th><th class="n">Behavior (30 d peak)</th><th class="n">Model (30 d peak)</th><th class="n">Risk now</th><th>Open period</th></tr></thead><tbody>
   ${o.employees.map(e => `<tr class="click" onclick="location.hash='#/case/${encodeURIComponent(e.user)}'"><td><b>${esc(e.user)}</b></td><td class="n">${fmt(e.ba_peak_30d, 1)}</td><td class="n">${fmt(e.model_peak_30d, 1)}</td>
     <td class="n">${riskTag(e.risk_engine)}</td><td>${e.open_period ? `${miniStages(e.open_period.stages)} <span class="small">since ${esc(e.open_period.start)}</span>` : `<span class="mut small">none</span>`}</td></tr>`).join("")}</tbody></table></div>
  <div class="tiles">
   <div class="tile"><div class="l">Both flag</div><div class="v">${a.both ?? 0}</div><div class="d">days where model and Behavior agree</div></div>
   <div class="tile"><div class="l">Only the model</div><div class="v">${a.model_only ?? 0}</div><div class="d">sudden, isolated anomalies</div></div>
   <div class="tile"><div class="l">Only the Behavior Agent</div><div class="v">${a.behavior_only ?? 0}</div><div class="d">lasting drift</div></div>
   <div class="tile"><div class="l">Neither</div><div class="v">${fmt(a.neither ?? 0)}</div><div class="d">ordinary days</div></div>
  </div>
  <div class="card"><h2>Where each score flags, per employee</h2><div class="desc">Top row: model flags. Bottom row: Behavior Agent alarm days. Outlined: both.</div>
   <div class="legend"><span><span class="lg-dot" style="background:var(--s-model);border-radius:2px"></span>Model flag</span><span><span class="lg-dot" style="background:var(--s-ba);border-radius:2px"></span>Behavior alarm</span></div>
   ${flagged.length && days ? `<div class="chart" id="c-strips"></div>` : empty("No flag yet", "")}</div>
  <div class="card"><h2>Unusual events per day, by source</h2><div class="desc">Last 90 days.</div>
   <div class="legend">${SRC.map(s => `<span><span class="lg-dot" style="background:var(--src-${s});border-radius:2px"></span>${SRCN[s]}</span>`).join("")}</div><div class="chart" id="c-alerts"></div></div>
  <div class="card"><h2>Employees flagged per day</h2><div class="legend"><span><span class="lg-line" style="background:var(--s-model)"></span>Model flag</span><span><span class="lg-line" style="background:var(--s-ba)"></span>Behavior alarm</span></div><div class="chart" id="c-flags"></div></div>
  <div class="small mut">Which simulated attacks each score detects: <code>reports/behavior/SCORE_COMPARISON.md</code>.</div>`;
  if(flagged.length && days) strips($("#c-strips"), flagged, days);
  const al = o.alerts_per_day;
  stackedBars($("#c-alerts"), al.days, al.by_source);
  lineChart($("#c-flags"), al.days, [{n:"Model", v:al.model_flags, c:"var(--s-model)"}, {n:"Behavior", v:al.behavior_flags, c:"var(--s-ba)"}], "employees");
}
