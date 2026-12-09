"""The Behavior Agent's investigation of ONE incident (opened by the risk engine, cyberia/risk/).

Called only when an incident opens or changes meaningfully (new source, risk grown by rise_ratio), never per event.
Code builds the evidence package from risk.db: the incident, the current risk, its evidence in time order (each with its
Fusion score, limit, rarity, reliability and what the model found most strange), related ordinary events of the same
employee (same file / USB / mail domain / web domain), the events just before, the employee's history and the previous
finding. The LLM separates observations (facts in the package) from hypotheses, links the events, compares with the
employee's normal behaviour and proposes next investigation steps. Code checks the answer (choice from a fixed list,
at least one innocent hypothesis, no number that is not in the package, no "proves" / "is malicious"). The LLM is never
told if the employee is real or simulated, never sees ground truth, and changes no risk and no incident."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime

from cyberia import artifacts
from cyberia.behavior_agent.event_explain import MOST_LIKELY, wording_errors
from cyberia.behavior_agent.features import describe
from cyberia.risk import engine, policy, store

log = logging.getLogger("behavior_agent.investigate")
VERSION = "investigate_v1"
SRC = {"authentication": "logon", "email": "email", "device": "USB device", "file": "file", "http": "web", "volume": "daily summary"}
CARD = {"personal": "own card (compared with their own normal behaviour)",
        "card of the last nightly run": "own card (compared with their own normal behaviour)",
        "group": "group card (compared with other employees)",
        "start scale": "no card yet (compared with an unknown new employee)",
        "start scale (no card yet)": "no card yet (compared with an unknown new employee)"}
KEYS = ("summary", "observations", "relationships", "compared_with_normal", "hypotheses", "most_likely", "next_steps")

SYSTEM = """You are the Behavior Agent of CYBERIA (insider-threat detection). The risk engine opened an INCIDENT for one
employee because suspicious evidence accumulated. Investigate it for a security administrator, in plain, simple English.
The package is built by code: "incident" (why it was opened), "risk_now", "evidence" (red events in time order: what
happened, the anomaly model's surprise and the limit of its source, how rare it is, how reliable, what the model found
most strange - that is WHAT was unusual, not why), "related_ordinary_events" (normal events of the same employee that
share a file, USB, mail domain or web domain with the evidence), "events_just_before", "employee" and "previous_finding".
Rules - breaking one makes the answer invalid:
1. Use ONLY the package. Never invent events, files, sites, scores, numbers or history. Copy numbers exactly.
2. "observations" are facts from the package only. Anything about intent goes in "hypotheses", written with
   "could" / "might". Never write "is malicious", "proves", "confirmed", "guilty".
3. Give at least one innocent hypothesis. Do not judge times with fixed working hours.
4. Anomaly scores are not probabilities of an attack. The model needs about 30 days of history: an employee with fewer
   days or no own card raises many alerts; with more days and an own card, "new employee" is unlikely.
5. "most_likely" is ONE of: "new employee or little history", "ordinary activity that looks unusual",
   "a change worth checking", "could be malicious". You decide nothing: a human does.
Answer with ONE JSON object and nothing else:
{"summary": "3 to 5 short sentences: what happened, in time order",
 "observations": [str], "relationships": [str: how events are linked],
 "compared_with_normal": "1 to 2 sentences", "hypotheses": [{"hypothesis": str, "innocent": true|false}],
 "most_likely": "one of the four", "next_steps": [str: what the administrator could check next]}"""


def _limits() -> dict:
    return artifacts.load().model_config.get("alert_thresholds_fit", {})


def pack(dataset: str, iid: str) -> dict:
    pol = policy.load(dataset)
    con = store.connect(store.path(dataset), readonly=True)
    try:
        inc = con.execute("SELECT * FROM incidents WHERE id=?", (iid,)).fetchone()
        if inc is None:
            raise KeyError(iid)
        u = inc["user"]; lim = _limits()
        ev = con.execute("SELECT * FROM incident_evidence WHERE incident_id=? ORDER BY at", (iid,)).fetchall()
        top = sorted(ev, key=lambda r: -(r["contribution"] or 0) * (r["reliability"] or 0))[:25]
        top = sorted(top, key=lambda r: r["at"])
        evidence = [{"time": r["at"], "source": SRC.get(r["module"], r["module"]), "what": r["what"],
                     "surprise": round(r["surprise"] or 0, 2), "limit": round(lim.get(r["module"], 0), 2),
                     "rarity": f"1 in {int(round(1 / max(r['rarity'] or 1, 1e-9))):,}".replace(",", " "),
                     "reliability": round(r["reliability"] or 0, 2), "most_strange": describe(r["top_feature"] or "") or r["top_feature"],
                     **({"later_note": r["later_note"]} if r["later_note"] else {})} for r in top]
        ids = {(r["module"], r["event_id"]) for r in ev}
        keys = set()
        for r in ev:
            row = con.execute("SELECT keys FROM scored_events WHERE module=? AND event_id=?", (r["module"], r["event_id"])).fetchone()
            keys |= set(json.loads(row["keys"] or "[]")) if row else set()
        rel = []
        if keys:
            q = ",".join("?" * len(keys))
            for r in con.execute(f"SELECT DISTINCT s.module, s.event_id, s.ts, s.what FROM event_keys k JOIN scored_events s "
                                 f"ON s.module=k.module AND s.event_id=k.event_id WHERE k.user=? AND k.key IN ({q}) AND s.contribution=0 "
                                 f"ORDER BY s.t DESC LIMIT 40", (u, *sorted(keys))):
                if (r["module"], r["event_id"]) not in ids:
                    rel.append({"time": r["ts"], "source": SRC.get(r["module"], r["module"]), "what": r["what"]})
        rel = sorted(rel[:12], key=lambda x: x["time"])
        first = ev[0]["at"] if ev else inc["opened_at"]
        before = [{"time": r["ts"], "source": SRC.get(r["module"], r["module"]), "what": r["what"]}
                  for r in con.execute("SELECT ts, module, what FROM scored_events WHERE user=? AND ts < ? AND module<>'volume' "
                                       "ORDER BY t DESC LIMIT 5", (u, first))][::-1]
        hist = con.execute("SELECT MIN(ts), COUNT(DISTINCT day) FROM scored_events WHERE user=? AND module<>'volume'", (u,)).fetchone()
        card = con.execute("SELECT card_source FROM scored_events WHERE user=? ORDER BY t DESC LIMIT 1", (u,)).fetchone()
        snap = engine.snapshot(con, u, pol)
        prev = con.execute("SELECT body FROM findings WHERE incident_id=? AND status='explained' ORDER BY id DESC LIMIT 1", (iid,)).fetchone()
    finally:
        con.close()
    missing = []
    ds = artifacts.ROOT / "data" / "pipeline" / dataset / "data_status.json"
    if ds.exists():
        try:
            missing = (json.loads(ds.read_text(encoding="utf-8")).get(u) or {}).get("missing") or []
        except Exception:
            pass
    pb = json.loads(prev["body"]) if prev else None
    return {"incident": {"id": iid, "employee": u, "opened_at": inc["opened_at"], "why_opened": inc["reason"],
                         "sources": [SRC.get(m, m) for m in json.loads(inc["modules"] or "[]")], "evidence_count": inc["n_evidence"],
                         "evidence_shown": len(evidence)},
            "risk_now": {"long_risk": snap["long"], "short_risk": snap["short"], "state": snap["state"],
                         "accumulated_threshold": pol["trigger"]["accumulated"]},
            "evidence": evidence, "related_ordinary_events": rel, "events_just_before": before,
            "employee": {"first_seen": (hist[0] or "")[:10], "days_with_activity": hist[1],
                         "card": CARD.get(card["card_source"] if card else "", "unknown"), "sources_not_collected": missing},
            "previous_finding": ({"summary": pb.get("summary"), "most_likely": pb.get("most_likely")} if pb else None)}


def validate(ans: dict, pk: dict) -> list[str]:
    errs = [f"missing key {k}" for k in KEYS if k not in ans]
    if errs:
        return errs
    if ans["most_likely"] not in MOST_LIKELY:
        errs.append(f"most_likely must be one of {list(MOST_LIKELY)}")
    hy = ans.get("hypotheses") or []
    if not isinstance(hy, list) or not any(isinstance(x, dict) and x.get("innocent") is True for x in hy):
        errs.append("give at least one innocent hypothesis (innocent: true)")
    return errs + wording_errors(ans, pk)


def investigate(dataset: str, iid: str, reasoner=None, attempts: int = 3) -> dict:
    """Build the package, ask the LLM (checked by code), save the finding in risk.db and return it."""
    pk = pack(dataset, iid)
    h = hashlib.sha256(json.dumps([VERSION, pk], sort_keys=True, default=str).encode()).hexdigest()[:16]
    if reasoner is None:
        from dotenv import load_dotenv
        load_dotenv(artifacts.ROOT / ".env")
        from cyberia.behavior_agent.llm import DayLLM
        reasoner = DayLLM(max_tokens=16384)
    from cyberia.behavior_agent.llm import parse_json
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(pk, ensure_ascii=False, default=str)}]
    last, out, used = [], None, None
    for _ in range(attempts):
        try:
            raw, used = reasoner.complete(msgs)
            ans = parse_json(raw)
        except Exception as e:
            last = [str(e)[:200]]; continue
        errs = validate(ans, pk)
        if not errs:
            out = {k: ans[k] for k in KEYS}; break
        last = errs
        msgs += [{"role": "assistant", "content": raw},
                 {"role": "user", "content": "Your answer was rejected: " + "; ".join(errs[:10]) + ". Answer again with ONE JSON object."}]
    status = "explained" if out else "not explained"
    body = out or {"error": "; ".join(last)[:500]}
    with engine.LOCK:
        con = store.connect(store.path(dataset))
        try:
            con.execute("INSERT INTO findings(incident_id, written, status, source, hash, body) VALUES(?,?,?,?,?,?)",
                        (iid, datetime.now().isoformat(timespec="seconds"), status, f"llm:{used}" if used else None, h,
                         json.dumps(body, ensure_ascii=False)))
            con.execute("UPDATE incidents SET needs_finding=0, finding_long=?, finding_modules=modules WHERE id=?",
                        (pk["risk_now"]["long_risk"], iid))
            con.commit()
        finally:
            con.close()
    return {"status": status, **body, "source": used, "hash": h}


def pending(dataset: str, limit: int = 3) -> list[str]:
    p = store.path(dataset)
    if not p.exists():
        return []
    con = store.connect(p, readonly=True)
    try:
        return [r[0] for r in con.execute("SELECT id FROM incidents WHERE status='open' AND needs_finding=1 "
                                          "ORDER BY last_evidence_at DESC LIMIT ?", (limit,))]
    finally:
        con.close()
