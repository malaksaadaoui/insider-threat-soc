"""One HTML page with EVERY employee and EVERY scored event: what happened, the model's score and the verdict.

    python -m cyberia.behavior_agent.all_events_page [--dataset unified]
    -> reports/<dataset>/all_events.html   (also written at the end of every pipeline run)

Reads only what the daily run wrote: personal_scores.csv, cards.json, the CSVs (for the event details), _ranking.json.
Nothing is recomputed and no LLM is called."""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cyberia import artifacts

ROOT = artifacts.ROOT


def _read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, dtype=str, keep_default_na=False) if p.exists() else pd.DataFrame()


def _vol_detail(row: pd.Series) -> str:
    """Daily summary token: the activities of the day with the largest ratio vs the employee's previous 30 days."""
    items = []
    for c in row.index:
        if not c.endswith("_day_log1p"):
            continue
        base = c[:-len("_day_log1p")]
        n = math.expm1(float(row[c] or 0))
        r = row.get(base + "_vs30d")
        if n >= 0.5 and r is not None and r == r:
            items.append((math.exp(float(r)), base, n))
    items.sort(reverse=True)
    def one(x, b, n):
        rel = "no previous days to compare" if abs(x - (n + 1)) < 0.05 * (n + 1) else f"{x:.1f}x the 30-day average"
        return f"{b.replace('_', ' ').replace(' n', '')}: {n:.0f} today ({rel})"
    return "; ".join(one(*t) for t in items[:4]) or "little activity"


def details(csv_dir: Path, path_adapter: str | None, sources_out: dict | None = None, built: dict | None = None) -> dict:
    """(module, event_id) -> one line describing what happened (observed facts only).
    sources_out (optional) receives (module, token event_id) -> raw event ids grouped in the token (web hours)."""
    from cyberia.preprocess import fusion
    b = built if built is not None else fusion.build_all(csv_dir, path_adapter=path_adapter)
    out = {}
    em = _read_csv(csv_dir / "email.csv").set_index("id") if (csv_dir / "email.csv").exists() else pd.DataFrame()
    hv = _read_csv(csv_dir / "http.csv")
    url = dict(zip(hv["id"], hv["url"])) if len(hv) else {}
    for m, f in b["modules"].items():
        if f is None or not len(f):
            continue
        for r in f.to_dict("records"):
            eid = str(r["event_id"]); act = str(r.get("activity", m)); pc = str(r.get("pc", ""))
            if m == "authentication":
                d = f"{act} on {pc}"
            elif m == "device":
                d = f"USB {act} on {pc}" + (f" ({int(r.get('raw_ft_n_paths') or 0)} paths on the drive)" if act == "Connect" else "")
            elif m == "file":
                usb = " → TO USB" if r.get("to_removable_media") else (" ← FROM USB" if r.get("from_removable_media") else "")
                d = f"{act} {r.get('filename', '')}{usb}"
            elif m == "email":
                e = em.loc[eid] if eid in em.index else None
                to = "" if e is None else ", ".join(x for x in [e.get("to", ""), e.get("cc", ""), e.get("bcc", "")] if x)
                flags = [k for k, c in (("external", "has_external"), ("attachment", "has_attachment"), ("BCC", "has_bcc"), ("large", "is_large")) if r.get(c)]
                d = f"{act} to {to[:120] or '?'}" + (f" [{', '.join(flags)}]" if flags else "")
            elif m == "http":
                src = r.get("source_ids") or []
                if sources_out is not None:
                    sources_out[(m, eid)] = [str(i) for i in src]
                doms = sorted({str(url.get(str(i), "")).split("/")[2] if "//" in str(url.get(str(i), "")) else str(url.get(str(i), "")) for i in src} - {""})
                cats = [c[4:].replace("_", " ") for c in ("cat_leak_hacktivism", "cat_hacking_security", "cat_cloud_storage", "cat_job_search", "cat_webmail")
                        if float(r.get(c) or 0) > 0]
                d = f"{int(r.get('n_requests') or len(src))} web request(s) in this hour: {', '.join(doms[:6])}" + (f" [{', '.join(cats)}]" if cats else "")
            else:
                d = act
            out[(m, eid)] = d
    v = b["volume"]
    for r in v.to_dict("records") if len(v) else []:
        out[("volume", str(r["event_id"]))] = "Daily summary — " + _vol_detail(pd.Series(r))
    return out


def build(dataset: str = "unified", path_adapter: str | None = "path_adapter_v1") -> Path:
    from cyberia.behavior_agent.features import describe
    csv_dir = ROOT / "data" / "pipeline" / dataset
    rep_dir = ROOT / "reports" / dataset
    p = pd.read_csv(csv_dir / "personal_scores.csv", dtype={"event_id": str})
    p["provisional"] = p["provisional"].astype(str).str.lower() == "true"
    cards = json.loads((csv_dir / "cards.json").read_text(encoding="utf-8")) if (csv_dir / "cards.json").exists() else {}
    rank = json.loads((rep_dir / "_ranking.json").read_text(encoding="utf-8"))
    pol = rank.get("policy", {})
    lim_rev = float(str(pol.get("priority", {}).get("review", ">= 2.5")).split(">=")[-1])
    lim_inv = float(str(pol.get("priority", {}).get("investigate", ">= 5.0")).split(">=")[-1])
    reports = {}                                    # no whole-history LLM report any more
    thr = {k: round(float(v), 2) for k, v in artifacts.load().model_config.get("alert_thresholds_fit", {}).items()}
    det = details(csv_dir, path_adapter)
    why = {}
    for u, r in reports.items():
        for e in r.get("suspicious_events", []):
            it = e.get("interpretation") or {}
            if it.get("why_suspicious"):
                why[(e["source"], str(e["event_id"]))] = {"ref": e["ref"], "why": it["why_suspicious"]}
    meaning, emps = {}, []
    for r in rank["employees"]:
        u = r["user"]; g = p[p["user"] == u].sort_values("timestamp")
        rep = reports.get(u) or {}
        iv = {}
        sc = {"label": iv.get("title"), "confidence": iv.get("confidence"), "hypothesis": iv.get("hypothesis"),
              "benign_explanations": iv.get("benign")}
        c = cards.get(u) or {}
        real = g[g["module"] != "volume"]
        ts = pd.to_datetime(real["timestamp"]) if len(real) else pd.to_datetime(g["timestamp"])
        evs = []
        for x in g.itertuples():
            tf = str(x.top_feature)
            if tf not in meaning:
                meaning[tf] = describe(tf)
            verdict = "alert" if (x.alert == 1 and not x.provisional) else ("provisional" if x.alert == 1 else "normal")
            w = why.get((x.module, str(x.event_id)))
            evs.append([str(x.timestamp)[:19].replace("T", " "), x.module, det.get((x.module, str(x.event_id)), x.module),
                        round(float(x.surprise), 2), thr.get(x.module), round(float(x.event_risk), 4), verdict, tf,
                        round(float(x.base_surprise), 2), int(x.history_days) if x.history_days == x.history_days else 0,
                        w["ref"] if w else "", w["why"] if w else ""])
        mods = [{"source": m, "own": v.get("own_events", 0), "weight": v.get("own_weight", 0), "scale": v.get("scale_vs_start", 1.0),
                 "limit": thr.get(m)} for m, v in (c.get("modules") or {}).items()]
        lf = c.get("learnt_from_days") or []
        emps.append({"user": u, "rank": r["rank"], "score": r["score"], "priority": r["priority"], "origin": r.get("origin") or "",
                     "window": r.get("window") or [], "daily": r.get("daily_activity_alerts", 0), "bursts": r.get("alert_bursts", 0),
                     "top_days": r.get("top_days", []),
                     "first": str(ts.min())[:16] if len(ts) else "", "last": str(ts.max())[:16] if len(ts) else "",
                     "active_days": int(ts.dt.normalize().nunique()) if len(ts) else 0,
                     "card": {"has": bool(c), "in_force": c.get("in_force_from"), "from": lf[0] if lf else None,
                              "to": lf[-1] if lf else None, "clean": c.get("clean_days_used"), "clean_total": c.get("clean_days_total"),
                              "scored": c.get("days_scored"), "mods": mods},
                     "summary": rep.get("summary") or "", "scenario": sc.get("label") or "", "confidence": sc.get("confidence") or "",
                     "hypothesis": sc.get("hypothesis") or "", "benign": sc.get("benign_explanations") or [],
                     "llm": (rep.get("interpretation_status") or {}).get("status") or "",
                     "n": len(evs), "n_alert": sum(e[6] == "alert" for e in evs), "n_prov": sum(e[6] == "provisional" for e in evs),
                     "events": evs})
    data = {"through": rank["through_day"], "dataset": dataset, "thresholds": thr, "meaning": meaning,
            "lim_review": lim_rev, "lim_investigate": lim_inv, "employees": emps}
    out = rep_dir / "all_events.html"
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    return out


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CYBERIA – results per employee</title>
<style>
:root{--bg:#f5f6f8;--ink:#1d2330;--mut:#6b7385;--line:#e2e5eb;--red:#c62828;--amb:#b26a00;--grn:#2e7d32}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{background:#1d2330;color:#fff;padding:16px 26px}header h1{margin:0;font-size:20px}header p{margin:4px 0 0;color:#b9c0cf;font-size:13px}
main{max-width:1250px;margin:0 auto;padding:18px 22px 60px}
h2{font-size:22px;margin:0;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
h3{font-size:15px;margin:18px 0 8px;padding-bottom:4px;border-bottom:2px solid var(--line)}
.box{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 20px;margin:0 0 22px}
.badge{display:inline-block;padding:1px 9px;border-radius:10px;font-size:12px;font-weight:600}
.investigate,.alert{background:#fde7e7;color:var(--red)}.review{background:#fff3e0;color:var(--amb)}.normal,.ok{background:#e8f5e9;color:var(--grn)}
.provisional{background:#eceff3;color:#555}
table{border-collapse:collapse;width:100%}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{background:#eef1f5;font-size:12px}td.n{text-align:right;white-space:nowrap}td.t{white-space:nowrap;font-size:12.5px}
.mut{color:var(--mut)}.small{font-size:12.5px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px}
.kv{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:8px 12px}.kv b{display:block;font-size:17px}.kv span{font-size:12px;color:var(--mut)}
.scale{position:relative;height:14px;background:linear-gradient(90deg,#e8f5e9 0,#e8f5e9 var(--r),#fff3e0 var(--r),#fff3e0 var(--i),#fde7e7 var(--i));border-radius:7px;margin:22px 0 22px}
.scale .m{position:absolute;top:-6px;width:4px;height:26px;background:#1d2330;border-radius:2px}
.scale .m span{position:absolute;top:-19px;left:-30px;width:64px;text-align:center;font-size:12px;font-weight:700}
.scale .l{position:absolute;top:16px;font-size:11px;color:var(--mut);transform:translateX(-50%)}
.llm{background:#f3f7ff;border:1px solid #d6e2fb;border-radius:8px;padding:10px 14px}
.why{background:#f3f7ff;border-left:3px solid #6f95e0;padding:6px 10px;margin-top:6px;font-size:13px}
.ev td{border-bottom:none}.evsep td{border-bottom:1px solid var(--line);padding:0}
.bar{height:6px;background:#eceff3;border-radius:3px;position:relative;width:120px;margin-top:4px}.bar i{position:absolute;left:0;top:0;height:6px;border-radius:3px}
.bar u{position:absolute;top:-3px;width:2px;height:12px;background:#1d2330}
nav table td,nav table th{font-size:13px}nav a{color:#1f5fbf;text-decoration:none;font-weight:600}
details summary{cursor:pointer;color:#1f5fbf;margin:8px 0}
.note{font-size:12.5px;color:var(--mut);margin:4px 0 8px}
</style></head><body>
<header><h1>CYBERIA – results per employee</h1><p id="sub"></p></header>
<main><div class="box"><nav id="nav"></nav></div><div id="emps"></div></main>
<script>
const D = __DATA__;
const SRC = {authentication:"logon",email:"email",device:"USB device",file:"file",http:"web",volume:"daily summary"};
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const MAXS = Math.max(D.lim_investigate*1.4, ...D.employees.map(e=>e.score*1.1));
document.getElementById("sub").textContent = `Activity up to ${D.through} · ${D.employees.length} employees · ${D.employees.reduce((a,e)=>a+e.n,0)} events scored. ` +
  `The model gives every score.`;

document.getElementById("nav").innerHTML = `<h3 style="margin-top:0">Summary</h3><table><tr><th>#</th><th>Employee</th><th>First activity</th><th>Score</th><th>Limit</th><th>Decision</th>
  <th>Alerts</th></tr>${D.employees.map(e=>`<tr><td>${e.rank}</td><td><a href="#${esc(e.user)}">${esc(e.user)}</a> <span class="mut small">${esc(e.origin)}</span></td>
  <td>${esc(e.first)}</td><td class="n"><b>${e.score}</b></td><td class="small">review ≥ ${D.lim_review} · investigate ≥ ${D.lim_investigate}</td>
  <td><span class="badge ${e.priority}">${e.priority}</span></td><td class="n">${e.n_alert}</td></tr>`).join("")}</table>`;

function evRow(r, showWhy){
  const lim=r[4]||1, w=Math.min(1,r[3]/(lim*1.5)), lm=1/1.5, col=r[6]==="alert"?"var(--red)":r[6]==="provisional"?"#9aa3b2":"var(--grn)";
  const v = r[6]==="alert"?'<span class="badge alert">ALERT</span>':r[6]==="provisional"?'<span class="badge provisional">provisional · 0 pts</span>':'<span class="badge ok">normal</span>';
  return `<tr class="ev"><td class="t">${esc(r[0])}</td><td>${SRC[r[1]]||r[1]}</td><td class="small">${esc(r[2])}</td>
    <td class="n"><b>${r[3].toFixed(2)}</b> / ${lim}<div class="bar"><i style="width:${w*100}%;background:${col}"></i><u style="left:${lm*100}%"></u></div></td>
    <td>${v}</td><td class="small">${esc(D.meaning[r[7]]||r[7])}</td></tr>
    ${showWhy?`<tr class="ev"><td></td><td colspan="5">${r[11]?`<div class="why"><b>LLM reasoning (${esc(r[10])}):</b> ${esc(r[11])}</div>`:'<div class="note">No LLM reasoning for this event.</div>'}</td></tr>`:""}
    <tr class="evsep"><td colspan="6"></td></tr>`;
}
const HEAD = `<tr><th>Time</th><th>Source</th><th>What happened (from the logs)</th><th>Surprise / limit</th><th>Verdict</th><th>Most unexpected thing</th></tr>`;

document.getElementById("emps").innerHTML = D.employees.map((e,i)=>{
  const c=e.card, alerts=e.events.filter(r=>r[6]==="alert"||r[11]), prov=e.events.filter(r=>r[6]==="provisional"&&!r[11]);
  const pos=x=>Math.min(100,x/MAXS*100);
  return `<section class="box" id="${esc(e.user)}">
  <h2>#${e.rank} ${esc(e.user)} <span class="badge ${e.priority}">${e.priority.toUpperCase()}</span> <span class="mut small">${esc(e.origin)}</span></h2>

  <h3>1. Score and limit</h3>
  <div class="scale" style="--r:${pos(D.lim_review)}%;--i:${pos(D.lim_investigate)}%">
    <div class="m" style="left:${pos(e.score)}%"><span>${e.score}</span></div>
    <div class="l" style="left:${pos(D.lim_review)}%">review ${D.lim_review}</div><div class="l" style="left:${pos(D.lim_investigate)}%">investigate ${D.lim_investigate}</div></div>
  <div class="small">Score <b>${e.score}</b> over the last 28 days (${esc(e.window[0]||"")} → ${esc(e.window[1]||"")}).
    ${e.score>=D.lim_investigate?`It is above the investigate limit (${D.lim_investigate}).`:e.score>=D.lim_review?`It is above the review limit (${D.lim_review}) but under the investigate limit (${D.lim_investigate}).`:`It is under the review limit (${D.lim_review}): nothing to do.`}
    Points: an unusual day (daily summary alert) = 2.5, an alert burst = 1.5. Old points lose half their value every 7 days.</div>
  ${e.top_days.length?`<table style="margin-top:8px;max-width:640px"><tr><th>Day</th><th>Why points</th><th>Points</th><th>Value today</th></tr>
    ${e.top_days.map(d=>`<tr><td>${esc(d.day)}</td><td class="small">${[d.daily_activity_alert?"unusual day":"",d.alert_burst?"alert burst":""].filter(Boolean).join(" + ")} · ${d.firm_alerts} event alerts</td><td class="n">${d.points}</td><td class="n">${d.weighted}</td></tr>`).join("")}</table>`
    :'<div class="note">No day gave points in the last 28 days.</div>'}

  <h3>2. First time at work</h3>
  <div class="grid">
    <div class="kv"><b>${esc(e.first)}</b><span>first activity collected</span></div>
    <div class="kv"><b>${esc(e.last)}</b><span>last activity</span></div>
    <div class="kv"><b>${e.active_days}</b><span>days with activity</span></div>
    <div class="kv"><b>${e.n}</b><span>events scored by the model</span></div></div>

  <h3>3. Personal card</h3>
  ${c.has&&c.clean?`<div class="small">Learnt from <b>${c.clean} clean days</b> (${esc(c.from)} → ${esc(c.to)}), out of ${c.scored} days scored (${c.clean_total} clean).
     In force since <b>${esc(c.in_force)}</b>. A clean day = a day with no alert. The last 14 days are not used yet (quarantine).</div>
   <table style="margin-top:8px"><tr><th>Source</th><th>Own normal events used</th><th>Weight of own habits</th><th>Ruler vs the generic model</th><th>Alert limit (same for everybody)</th></tr>
   ${c.mods.map(m=>`<tr><td>${SRC[m.source]||m.source}</td><td class="n">${m.own}</td><td class="n">${Math.round(m.weight*100)}%</td>
     <td class="small">×${m.scale} ${m.scale>1.03?"→ this person's normal is more varied, so the same event looks <b>less</b> surprising":m.scale<0.97?"→ this person is very regular, so the same event looks <b>more</b> surprising":"→ about the same as the generic model"}</td>
     <td class="n">${m.limit ?? "–"}</td></tr>`).join("")}</table>
   <div class="note">Weight = how much the card trusts this person's own habits (more own events → more weight; the rest comes from the generic model).</div>`
   :`<div class="note">No personal habits learnt yet: ${c.has?`0 clean days usable (activity started ${esc(e.first)}; the card only uses days older than 14 days)`:"no card"}. The model uses the generic ruler (the same as for any unknown employee), and alerts that need history give 0 points.</div>`}

  <h3>4. Malicious (alert) events and LLM reasoning — ${e.n_alert} alerts${alerts.length>e.n_alert?` (+ ${alerts.length-e.n_alert} other events the LLM commented on)`:""}</h3>
  ${e.summary?`<div class="llm"><b>LLM summary</b> <span class="mut small">(${esc(e.llm)}; a hypothesis, not a fact)</span><div>${esc(e.summary)}</div>
     ${e.scenario?`<div style="margin-top:6px"><b>LLM interpretation:</b> ${esc(e.scenario)} <span class="badge provisional">confidence ${esc(e.confidence)}</span></div><div class="small">${esc(e.hypothesis)}</div>`:""}
     ${e.benign.length?`<div class="small" style="margin-top:4px"><b>Innocent explanations:</b> ${e.benign.map(esc).join(" · ")}</div>`:""}</div>`
    :`<div class="note">No LLM report: only the top-ranked employees get one. The alerts below are the model's results only.</div>`}
  ${alerts.length?`<table style="margin-top:10px">${HEAD}${alerts.map(r=>evRow(r,!!e.summary)).join("")}</table>`:'<div class="note">No alert.</div>'}
  ${prov.length?`<details><summary>${prov.length} provisional alerts (above the limit, but the person is new, so 0 points)</summary><table>${HEAD}${prov.map(r=>evRow(r,false)).join("")}</table></details>`:""}
  <details ontoggle="if(this.open&&!this.dataset.done){this.querySelector('tbody').innerHTML=D.employees[${i}].events.map(r=>evRow(r,false)).join('');this.dataset.done=1}">
    <summary>Show all ${e.n} events of ${esc(e.user)}</summary><table><thead>${HEAD}</thead><tbody></tbody></table></details>
  </section>`}).join("");
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified")
    a = ap.parse_args()
    print(build(a.dataset))


if __name__ == "__main__":
    main()
