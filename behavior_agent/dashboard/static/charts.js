"use strict";
// Charts. caseTimeline: the analyst's timeline (risk per day, suspicious period, 5 source lanes).
// The rest (stacked bars, lines, flag strips) is used by the Lab only.

// ============================================================== case timeline
function caseTimeline(el, T, range){
  const last = D(T.last || dstr(Date.now())), first = D(T.first || T.last);
  const t1 = last + dayMs, t0 = range === "all" ? first : Math.max(first, t1 - range * dayMs);
  const W = el.clientWidth || 1000, m = {l:112, r:16}, iw = W - m.l - m.r, x = t => m.l + (t - t0) / (t1 - t0) * iw;
  const truth = truthOn() ? (T.truth_days || {}) : null;
  const rows = [{k:"risk", h:96}, ...SRC.map(s => ({k:"lane", s, h:26})), ...(truth ? [{k:"truth", h:22}] : [])];
  let yy = 24; rows.forEach(r => { r.y = yy; yy += r.h + 6 }); const H = yy + 24;
  const inR = t => t >= t0 && t < t1, et = e => Date.parse(e.t.replace(" ", "T") + "Z");
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Timeline: risk per day and the events of the 5 sources">`;
  (T.periods || []).forEach(p => { const a = Math.max(t0, D(p.start)), b = Math.min(t1, D(p.end) + dayMs); if(b <= a) return;
    s += `<rect x="${x(a)}" y="2" width="${x(b) - x(a)}" height="${H - 26}" fill="var(--period)"/><line x1="${x(a)}" x2="${x(a)}" y1="2" y2="${H - 24}" stroke="var(--periodline)"/>`
       + `<text x="${x(a) + 4}" y="14" style="fill:var(--ink);font-weight:600">${p.open ? "Sustained pattern" : "Earlier pattern"} · ${p.days} d</text>` });
  timeTicks(t0, t1).forEach(t => { s += `<line x1="${x(t)}" x2="${x(t)}" y1="${rows[0].y}" y2="${H - 24}" stroke="var(--grid)"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${mmdd(t)}</text>` });
  // risk: the day's highest risk-engine score (bars: the score is only known at each event)
  const R = rows[0], yr = v => R.y + R.h - v / 100 * R.h, bw = Math.max(2, iw / ((t1 - t0) / dayMs) - 1);
  s += `<text x="8" y="${R.y + 14}" class="ttl">Risk</text><text x="8" y="${R.y + 30}">highest of the day</text>`;
  [0, 50, 100].forEach(v => s += `<text x="${m.l - 6}" y="${yr(v) + 4}" text-anchor="end">${v}</text>`);
  s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${yr(90)}" y2="${yr(90)}" stroke="var(--crit)" stroke-dasharray="4 3" opacity=".7"/><text x="${m.l + iw}" y="${yr(90) - 4}" text-anchor="end" style="fill:var(--crittx)">90 = incident</text>`;
  (T.risk_daily || []).filter(d => inR(D(d.day)) && d.score > 0).forEach(d => {
    s += `<rect x="${x(D(d.day))}" y="${yr(d.score)}" width="${bw}" height="${yr(0) - yr(d.score)}" rx="1" fill="${d.score >= 90 ? "var(--crit)" : d.score >= 45 ? "var(--warn)" : "var(--axis)"}"/>` });
  s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${yr(0)}" y2="${yr(0)}" stroke="var(--axis)"/>`;
  rows.filter(r => r.k === "lane").forEach(r => {
    s += `<text x="8" y="${r.y + r.h / 2 + 4}" style="fill:var(--ink)">${SRCN[r.s]}</text><line x1="${m.l}" x2="${m.l + iw}" y1="${r.y + r.h / 2}" y2="${r.y + r.h / 2}" stroke="var(--grid)"/>`;
    const evs = (T.events || []).filter(e => e.m === r.s && inR(et(e)));
    evs.filter(e => e.v !== "alert").forEach(e => { const X = x(et(e)); s += `<line x1="${X}" x2="${X}" y1="${r.y + 7}" y2="${r.y + r.h - 7}" stroke="var(--normal-ev)"/>` });
    evs.filter(e => e.v === "alert").forEach(e => { const X = x(et(e)); s += `<rect x="${X - 2}" y="${r.y + 3}" width="4" height="${r.h - 6}" rx="2" fill="var(--src-${r.s})" stroke="var(--surface)" stroke-width="1"/>` }) });
  if(truth){ const r = rows[rows.length - 1]; s += `<text x="8" y="${r.y + 15}" class="ttl">Ground truth</text>`;
    Object.keys(truth).forEach(d => { if(!inR(D(d))) return; s += `<rect x="${x(D(d))}" y="${r.y + 4}" width="${Math.max(2, x(D(d) + dayMs) - x(D(d)) - 1)}" height="14" fill="none" stroke="var(--ink)" stroke-width="1.5"/>` }) }
  s += `<line class="xh" y1="${rows[0].y}" y2="${H - 24}" stroke="var(--ink)" visibility="hidden"/><rect class="hit" x="${m.l}" y="0" width="${iw}" height="${H - 24}" fill="transparent"/></svg>`;
  el.innerHTML = s;
  const risk = Object.fromEntries((T.risk_daily || []).map(d => [d.day, d.score])), hit = el.querySelector(".hit"), xh = el.querySelector(".xh");
  hit.onmousemove = ev => { const r = hit.getBoundingClientRect(), t = t0 + (ev.clientX - r.left) / r.width * (t1 - t0), day = dstr(Math.floor(t / dayMs) * dayMs);
    const X = x(Math.floor(t / dayMs) * dayMs + dayMs / 2); xh.setAttribute("x1", X); xh.setAttribute("x2", X); xh.setAttribute("visibility", "visible");
    const evs = (T.events || []).filter(e => e.t.slice(0, 10) === day), pp = (T.periods || []).find(p => p.start <= day && day <= p.end);
    showTip(ev, `<div class="h">${day}</div>` + tr("Highest risk", risk[day] ?? "—")
      + `<div style="border-top:1px solid var(--line);margin:4px 0"></div>` + (SRC.map(sr => { const e = evs.filter(e => e.m === sr); return e.length ? tr(srcChip(sr), `${e.length}${e.some(x => x.v === "alert") ? ` · ${e.filter(x => x.v === "alert").length} unusual` : ""}`) : "" }).join("") || `<div class="mut">no event</div>`)
      + (pp ? `<div style="margin-top:4px"><b>In a sustained pattern</b> ${pp.start} → ${pp.end}</div>` : "")
      + (truth && truth[day] ? `<div><b>Truth:</b> ${esc(truth[day].join(", "))}</div>` : "")) };
  hit.onmouseleave = () => { hideTip(); xh.setAttribute("visibility", "hidden") };
}

// ============================================================== Lab charts (from the previous overview)
function ticks(v, n = 4){ const raw = Math.max(v, 1e-9) / n, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  const st = (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 && p >= 10 ? 2.5 : f <= 5 ? 5 : 10) * p, step = Math.max(st, v >= 1 ? 1 : st), max = Math.ceil(v / step) * step || step;
  const out = []; for(let t = 0; t <= max + 1e-9; t += step) out.push(+t.toFixed(6)); return {max, out} }
function niceMax(v){ if(v <= 0) return 1; const p = 10 ** Math.floor(Math.log10(v)), f = v / p; return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p }
function timeTicks(t0, t1, w){ const span = (t1 - t0) / dayMs, step = span > 200 ? 30 : span > 80 ? 14 : span > 30 ? 7 : span > 10 ? 2 : 1; const out = [];
  for(let t = t0; t <= t1; t += step * dayMs) out.push(t); return out }
// Overview chart 1: red events per day, stacked by source
function stackedBars(el, days, bySrc){
  const W = el.clientWidth || 800, H = 220, m = {l:40, r:8, t:8, b:28}, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const tot = days.map((_, i) => SRC.reduce((a, s) => a + bySrc[s][i], 0)), T = ticks(Math.max(1, ...tot)), ymax = T.max;
  const bw = iw / days.length, y = v => m.t + ih - v / ymax * ih;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Red events per day by source">`;
  for(const v of T.out){ s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>` }
  days.forEach((d, i) => { let acc = 0; SRC.forEach(sr => { const v = bySrc[sr][i]; if(!v) return; const y1 = y(acc + v), y0 = y(acc);
      s += `<rect x="${m.l + i * bw + 1}" y="${y1}" width="${Math.max(1, bw - 2)}" height="${Math.max(0, y0 - y1 - (acc ? 1 : 0))}" fill="var(--src-${sr})" rx="${acc + v === tot[i] ? 2 : 0}"/>`; acc += v }) });
  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(0)}" y2="${y(0)}" stroke="var(--axis)"/>`;
  days.forEach((d, i) => { if(i % Math.ceil(days.length / 8) === 0) s += `<text x="${m.l + i * bw + bw / 2}" y="${H - 8}" text-anchor="middle">${mmdd(D(d))}</text>` });
  s += `<text x="${m.l}" y="${H - 8}" dy="-14" class="small" opacity="0"></text><text transform="translate(10 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle">red events</text>`;
  s += `<rect class="hit" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent"/></svg>`;
  el.innerHTML = s;
  el.querySelector(".hit").onmousemove = ev => { const r = ev.target.getBoundingClientRect(), i = Math.min(days.length - 1, Math.max(0, Math.floor((ev.clientX - r.left) / r.width * days.length)));
    showTip(ev, `<div class="h">${days[i]}</div>` + SRC.map(sr => tr(srcChip(sr), bySrc[sr][i])).join("") + tr("<b>Total</b>", `<b>${tot[i]}</b>`)) };
  el.querySelector(".hit").onmouseleave = hideTip;
}

// Overview chart 2 + comparison: lines of counts on one axis (same unit)
function lineChart(el, days, series, yLabel){
  const W = el.clientWidth || 800, H = 180, m = {l:40, r:12, t:8, b:28}, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const T = ticks(Math.max(1, ...series.flatMap(s => s.v))), ymax = T.max, x = i => m.l + (days.length < 2 ? iw / 2 : i / (days.length - 1) * iw), y = v => m.t + ih - v / ymax * ih;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(yLabel)}">`;
  for(const v of T.out){ s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>` }
  s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${y(0)}" y2="${y(0)}" stroke="var(--axis)"/>`;
  days.forEach((d, i) => { if(i % Math.ceil(days.length / 8) === 0) s += `<text x="${x(i)}" y="${H - 8}" text-anchor="middle">${mmdd(D(d))}</text>` });
  series.forEach(se => { s += `<path d="${se.v.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join("")}" fill="none" stroke="${se.c}" stroke-width="2" stroke-linejoin="round"/>`; });
  s += `<text transform="translate(10 ${m.t + ih / 2}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>`;
  s += `<line class="xh" y1="${m.t}" y2="${m.t + ih}" stroke="var(--axis)" visibility="hidden"/><rect class="hit" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent"/></svg>`;
  el.innerHTML = s;
  const hit = el.querySelector(".hit"), xh = el.querySelector(".xh");
  hit.onmousemove = ev => { const r = hit.getBoundingClientRect(), i = Math.round((ev.clientX - r.left) / r.width * (days.length - 1));
    xh.setAttribute("x1", x(i)); xh.setAttribute("x2", x(i)); xh.setAttribute("visibility", "visible");
    showTip(ev, `<div class="h">${days[i]}</div>` + series.map(se => tr(`<span class="chip"><span class="lg-line" style="background:${se.c}"></span>${esc(se.n)}</span>`, se.v[i])).join("")) };
  hit.onmouseleave = () => { hideTip(); xh.setAttribute("visibility", "hidden") };
}

// comparison strips: per employee, the days each score flags
function strips(el, users, days){
  const W = el.clientWidth || 1000, m = {l:80, r:12}, iw = W - m.l - m.r, rowH = 30, H = users.length * rowH + 28;
  const t0 = D(days[0]), t1 = D(days[1]) + dayMs, x = t => m.l + (t - t0) / (t1 - t0) * iw, w = Math.max(2, iw / ((t1 - t0) / dayMs) - 1);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Flag days of each score per employee">`;
  timeTicks(t0, t1, iw).forEach(t => { s += `<line x1="${x(t)}" x2="${x(t)}" y1="0" y2="${H - 22}" stroke="var(--grid)"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${mmdd(t)}</text>` });
  users.forEach((u, i) => { const y = i * rowH + 2;
    s += `<text x="${m.l - 8}" y="${y + 17}" text-anchor="end" style="fill:var(--ink)"><a href="#/user/${encodeURIComponent(u.user)}">${esc(u.user)}</a></text>`;
    const both = new Set(u.model_days.filter(d => u.behavior_days.includes(d)));
    u.model_days.forEach(d => s += `<rect x="${x(D(d))}" y="${y + 3}" width="${w}" height="10" rx="2" fill="var(--s-model)"><title>${d}: model flag${both.has(d) ? " (both)" : ""}</title></rect>`);
    u.behavior_days.forEach(d => s += `<rect x="${x(D(d))}" y="${y + 15}" width="${w}" height="10" rx="2" fill="var(--s-ba)"><title>${d}: behavior alarm${both.has(d) ? " (both)" : ""}</title></rect>`);
    both.forEach(d => s += `<rect x="${x(D(d)) - 1}" y="${y + 1}" width="${w + 2}" height="26" rx="3" fill="none" stroke="var(--ink)" stroke-width="1.5"><title>${d}: both flag</title></rect>`);
    s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${y + rowH - 1}" y2="${y + rowH - 1}" stroke="var(--line)"/>` });
  s += `</svg>`; el.innerHTML = s;
}
