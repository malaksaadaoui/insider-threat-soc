"""The package the LLM analyses for ONE suspicious case, built only from what the other agents stored (read-only).

A case = an employee with open incidents (risk engine, conditions A/B/C, D = Behavior Agent period). Employees without
open incidents are never analysed. The package also lists the ALLOWED TARGETS (the employee, their computers seen in
the case, the external domains that received data): validate.py rejects any action aimed elsewhere."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta

from behavior_agent import artifacts
from behavior_agent.behavior_score import stage_of
from behavior_agent.risk import engine
from decision_agent.catalog import ACTIONS, KIND_MAX_PRIORITY, PRIORITIES

CONFIG = artifacts.ROOT / "config" / "decision_agent.json"


def constraints() -> dict:
    """config/decision_agent.json: protected domains (never blocked) and protected users (never suspended)."""
    try:
        raw = json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}
    except Exception:
        raw = {}
    return {"domains": {str(d).lower() for d in (raw.get("protected_domains") or {}).get("domains", [])},
            "users": {str(u).upper() for u in (raw.get("protected_users") or {}).get("users", [])}}


def _protected(domain: str, protected: set) -> bool:
    return any(domain == p or domain.endswith("." + p) for p in protected)

INTERNAL = artifacts.INTERNAL_DOMAIN.lower()
SRC = {"authentication": "logon", "email": "email", "device": "USB device", "file": "file", "http": "web", "volume": "daily summary"}
MAX_EVIDENCE = 40


def channel_of(module: str, what: str, top: str) -> str | None:
    """How data left the company, for an exfiltration-stage event (the Behavior Agent's own stage rule)."""
    if stage_of(module, what, top) != "exfiltration":
        return None
    t = str(top or "").lower()
    if module == "volume":
        return "usb" if "removable" in t else "upload" if "upload" in t else "external_mail" if "external" in t else None
    return {"file": "usb", "http": "upload", "email": "external_mail"}.get(module)


def domains_in(text: str) -> list[str]:
    t = str(text or "")
    out = [m.split("@", 1)[1].lower() for m in re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", t)]
    t = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", " ", t)
    out += [m.lower().removeprefix("www.") for m in re.findall(r"(?:https?://)?(?:www\.)?([a-z0-9-]+(?:\.[a-z0-9-]+)+)", t, re.I)
            if not re.fullmatch(r"[\d.]+", m)]
    bad_ext = (".exe", ".pdf", ".doc", ".docx", ".txt", ".zip", ".jpg", ".png", ".xlsx", ".csv")
    return list(dict.fromkeys(d for d in out if "." in d and not d.endswith(bad_ext)
                              and d != INTERNAL and not d.endswith("." + INTERNAL)))


def open_case_users(con) -> list[str]:
    """Cases: employees with at least one open incident (the AI can be asked about any of them, on the case page)."""
    return [r[0] for r in con.execute("SELECT DISTINCT user FROM incidents WHERE status='open' ORDER BY user")]


SUSPICIOUS_AT = 80          # risk engine score (0-100) above which an employee is suspicious (decided by the administrator)
PEAK_DAYS = 14              # ... at any moment of the last PEAK_DAYS days: a risk that faded overnight does not hide a case
RECENT_DAYS = 14            # evidence window for a suspicious employee who has no incident yet (incidents open at 90)


def suspicion(con, user: str, pol: dict, now: datetime | None = None) -> dict:
    """Is the employee suspicious? Yes when TWO independent signals agree:
      1. risk engine: the risk went above SUSPICIOUS_AT at any moment of the last PEAK_DAYS days (or is above it now),
         counting only what happened AFTER the administrator last closed one of their cases;
      2. Behavior Agent: a sustained pattern is open (the behaviour stayed above the employee's own normal for days).
    A high peak alone (status "review") is shown on the Data page, not alerted: on the presentation company the risk
    peak alone flagged 10 of 17 honest employees; with the two signals, none (docs/DECISION_AGENT.md)."""
    now = now or datetime.now()
    since = (now - timedelta(days=PEAK_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    closed = con.execute("SELECT MAX(resolved_at) FROM incidents WHERE user=? AND status='resolved'", (user,)).fetchone()[0]
    if closed:
        since = max(since, str(closed).replace("T", " "))
    peak = con.execute("SELECT score_after, at FROM risk_log WHERE user=? AND at >= ? AND score_after IS NOT NULL "
                       "ORDER BY score_after DESC, at DESC LIMIT 1", (user, since)).fetchone()
    risk_now = engine.snapshot(con, user, pol)["score"]
    peak_score, peak_at = (peak[0], peak[1]) if peak else (0, None)
    if risk_now >= peak_score:
        peak_score, peak_at = risk_now, now.strftime("%Y-%m-%d %H:%M:%S")
    high = peak_score > SUSPICIOUS_AT
    pattern = con.execute("SELECT 1 FROM ba_periods WHERE user=? AND open=1", (user,)).fetchone() is not None
    return {"now": risk_now, "peak": peak_score, "peak_at": peak_at, "high_peak": high, "pattern": pattern,
            "suspicious": high and pattern, "status": "suspicious" if high and pattern else "review" if high else "normal",
            "threshold": SUSPICIOUS_AT, "days": PEAK_DAYS}


def suspicious_users(con, pol: dict) -> list[str]:
    """SUSPICIOUS employees (suspicion()): shown in Cases, alerted, and analysed automatically by the Decision Agent."""
    users = [r[0] for r in con.execute("SELECT DISTINCT user FROM scored_events WHERE contribution > 0")]
    return sorted(u for u in users if suspicion(con, u, pol)["suspicious"])


def _json_file(dataset: str, name: str) -> dict:
    p = artifacts.ROOT / "data" / "pipeline" / dataset / name
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def case_package(con, user: str, pol: dict, dataset: str = "unified") -> dict | None:
    u = user.upper()
    incs = [dict(r) for r in con.execute("SELECT * FROM incidents WHERE user=? AND status='open' ORDER BY opened_at", (u,))]
    ids = [i["id"] for i in incs]
    q = ",".join("?" * len(ids))
    if incs:
        rows = [dict(r) for r in con.execute(f"SELECT module, event_id, at, what, top_feature FROM incident_evidence "
                                             f"WHERE incident_id IN ({q}) ORDER BY at", ids)]
    elif suspicion(con, u, pol)["suspicious"]:
        # suspicious (risk above 80 recently) but no open incident: the employee's recent unusual events
        since = (datetime.now() - timedelta(days=RECENT_DAYS)).strftime("%Y-%m-%d")
        rows = [dict(r) for r in con.execute("SELECT module, event_id, ts AS at, what, top_feature FROM scored_events "
                                             "WHERE user=? AND contribution > 0 AND day >= ? ORDER BY t", (u, since))]
    else:
        return None                                    # not suspicious: never analysed
    per = next((json.loads(r[0]) for r in con.execute("SELECT body FROM ba_periods WHERE user=? AND open=1", (u,))), None)
    if per:
        rows += [{"module": e["module"], "event_id": e["event_id"], "at": e["at"], "what": e["what"], "top_feature": e.get("top_feature")}
                 for e in per.get("evidence", [])]
    seen, ev = set(), []
    for r in sorted(rows, key=lambda r: str(r["at"])):
        k = (r["module"], str(r["event_id"]))
        if k in seen:
            continue
        seen.add(k)
        ch = channel_of(r["module"], r["what"], r["top_feature"])
        ev.append({"key": f"{k[0]}:{k[1]}", "at": str(r["at"])[:16], "source": SRC.get(r["module"], r["module"]),
                   "what": str(r["what"] or "")[:160], "stage": stage_of(r["module"], r["what"], r["top_feature"]),
                   "data_left_by": ch, "domains": domains_in(r["what"]) if ch in ("upload", "external_mail") else []})
    exf = [e for e in ev if e["data_left_by"]]
    received = sorted({d for e in exf for d in e["domains"]})
    habits = _json_file(dataset, "usual_habits.json").get(u) or {}
    pcs = sorted({c["pc"] for c in habits.get("computers_used", [])} | set(re.findall(r"\bon (PC-[\w-]+)", " ".join(e["what"] for e in ev))))
    status = _json_file(dataset, "data_status.json").get(u) or {}
    hist = [dict(r) for r in con.execute("SELECT verdict, resolved_at FROM incidents WHERE user=? AND status='resolved' AND verdict IS NOT NULL "
                                         "ORDER BY resolved_at DESC LIMIT 10", (u,))]
    finding = next((json.loads(r[0]) for r in con.execute(
        f"SELECT body FROM findings WHERE incident_id IN ({q}) AND status='explained' ORDER BY id DESC LIMIT 1", ids)), None) if ids else None
    snap = engine.snapshot(con, u, pol)
    shown = ev[-MAX_EVIDENCE:]
    cons = constraints()
    partners = sorted(d for d in received if _protected(d, cons["domains"]))
    return {
        "employee": u,
        "case": {"open_incidents": [{"id": i["id"], "opened_at": i["opened_at"][:16], "why_opened": i["reason"]} for i in incs],
                 "risk_now_0_100": snap["score"], "label": "sustained pattern" if per else "short burst"},
        "sustained_pattern": ({"days": per["days"], "stages_in_order": [s["stage"] for s in per["stages"]], "sources": per["sources"]}
                              if per else None),
        "data_left": {"events": len(exf), "by_channel": {c: sum(e["data_left_by"] == c for e in exf) for c in ("usb", "upload", "external_mail")
                                                         if any(e["data_left_by"] == c for e in exf)},
                      "external_domains_that_received_data": received},
        "unusual_events": shown, "unusual_events_total": len(ev),
        "earlier_verdicts": [{"verdict": h["verdict"], "closed": (h["resolved_at"] or "")[:10]} for h in hist],
        "collection_gaps": {"not_collected": status.get("missing") or [], "silent": status.get("silent") or []},
        "ai_investigation": ({"summary": finding.get("summary"), "most_likely": finding.get("most_likely")} if finding else None),
        "approved_partner_domains": partners,             # business partners (config): data sent there is ordinary business
        "allowed_targets": {"user": [] if u in cons["users"] else [u], "computer": pcs,
                            "domain": [d for d in received if d not in partners]},
        "allowed_actions": {a: {"kind": v["kind"], "target": v["target"],
                                "allowed_priorities": [p for p in PRIORITIES if int(p[1]) <= KIND_MAX_PRIORITY[v["kind"]]] }
                            for a, v in ACTIONS.items()},
    }


def facts_hash(pk: dict) -> str:
    """What makes a NEW recommendation necessary: the incidents, the evidence, the pattern, the verdicts (not the risk
    value, which decays every minute)."""
    keep = {"incidents": [i["id"] for i in pk["case"]["open_incidents"]], "evidence": [e["key"] for e in pk["unusual_events"]],
            "pattern": pk["sustained_pattern"], "verdicts": pk["earlier_verdicts"], "gaps": pk["collection_gaps"],
            "targets": pk["allowed_targets"], "partners": pk["approved_partner_domains"]}       # a constraint change -> re-analyse
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:16]
