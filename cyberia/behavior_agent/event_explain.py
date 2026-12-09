"""LLM explanation of ONE red event (an alert), in plain words, for the administrator.

Only for alerts, only when the administrator opens one (dashboard), then remembered in
data/pipeline/<dataset>/event_explanations.json (made again only if the event's evidence changes, e.g. live -> final).

Code builds a small evidence pack: the event, what the model found most unexpected (in words), how long the employee has
been seen, whether a personal card exists yet, the events just before, the day, their risk now. The LLM says
in plain words what happened and what it most likely is - a new employee with little history, ordinary activity that
looks unusual, a change worth checking, or something that could be malicious - always as a hypothesis, with innocent
explanations and what to check. Code checks the answer. The LLM is never told if the employee is real or simulated and
never sees any ground truth. It changes no score and decides nothing."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from datetime import datetime
from pathlib import Path

from cyberia import artifacts

log = logging.getLogger("behavior_agent.event_explain")
ROOT = artifacts.ROOT
VERSION = "event_explain_v1"
MOST_LIKELY = ("new employee or little history", "ordinary activity that looks unusual", "a change worth checking",
               "could be malicious")
FORBIDDEN = ["confirmed", "proves", "proof", "guilty", "definitely", "certainly", "without doubt", "after hours",
             "working hours", "business hours", "office hours"]
_lock = threading.Lock()

SYSTEM = """You are the Behavior Agent of CYBERIA (insider-threat detection). A security administrator who is NOT a data
scientist clicked on ONE event that the anomaly model marked as an alert. Explain it in plain, simple English.
The evidence pack is built by code: "event" (what happened, the model's surprise and the limit of its source: above the
limit = alert), "most_unexpected" (what the model found most unusual in this event, in words; this is what was strange,
not why), "employee" (how many days this employee has been seen, whether a personal card of their normal behaviour exists
yet, their attention priority, missing data sources), "same_day" (their day), "events_just_before" and
"risk_now" (the risk engine: state, risk, open incidents).
Rules - breaking one makes the answer invalid:
1. Use ONLY the evidence. Never invent events, files, sites, numbers or history. Copy numbers exactly.
2. Say what is most likely, choosing ONE of: "new employee or little history" (the model knows too little about this
   person, so many normal things look new), "ordinary activity that looks unusual", "a change worth checking",
   "could be malicious". Choose from the evidence, in your own judgement; you decide nothing, a human checks.
3. Everything about intent is a hypothesis: write "could", "might", never "is malicious", never "proves".
4. Give at least one innocent explanation. Do not judge times with fixed working hours.
5. Do not explain how the model works inside; say what was unusual and what it could mean.
Answer with ONE JSON object and nothing else:
{"in_plain_words": "2 to 4 short sentences: what the employee did and what looked unusual",
 "most_likely": "one of the four choices",
 "why": "1 to 3 sentences: why you chose it, from the evidence",
 "possible_explanations": [{"explanation": str, "innocent": true|false}],
 "what_to_check": [str]}"""


def path(dataset: str) -> Path:
    return ROOT / "data" / "pipeline" / dataset / "event_explanations.json"


def load(dataset: str) -> dict:
    p = path(dataset)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def pack_hash(pack: dict) -> str:
    return hashlib.sha256(json.dumps([VERSION, pack], sort_keys=True, default=str).encode()).hexdigest()[:16]


def validate(ans: dict, pack: dict) -> list[str]:
    errs = []
    for k in ("in_plain_words", "most_likely", "why", "possible_explanations", "what_to_check"):
        if k not in ans:
            errs.append(f"missing key {k}")
    if errs:
        return errs
    if ans["most_likely"] not in MOST_LIKELY:
        errs.append(f"most_likely must be one of {list(MOST_LIKELY)}")
    pe = ans.get("possible_explanations") or []
    if not isinstance(pe, list) or not any(isinstance(x, dict) and x.get("innocent") is True for x in pe):
        errs.append("give at least one innocent explanation (innocent: true)")
    return errs + wording_errors(ans, pack)


def wording_errors(ans: dict, pack: dict) -> list[str]:
    """No verdict words, and every number must come from the evidence pack (shared with the incident investigator)."""
    errs = []
    low = json.dumps(ans, ensure_ascii=False).lower()
    hits = [w for w in FORBIDDEN if w in low]
    if re.search(r"\b(is|was|are|were) (clearly )?malicious\b", low):
        hits.append("'is malicious' (write 'could be malicious')")
    if hits:
        errs.append(f"forbidden wording: {hits}")
    ev = json.dumps(pack, ensure_ascii=False, default=str)
    ints_ok, dec_ok = set(re.findall(r"\d+", ev)), set(re.findall(r"\d+\.\d+", ev))
    prose = re.sub(r"\d{4}-\d{2}-\d{2}|\d{4}-w\d{2}|\d{1,2}:\d{2}(:\d{2})?", " ", low)
    for x in set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", prose)):
        if x not in dec_ok and not any(abs(float(x) - float(v)) < 0.051 for v in dec_ok):
            errs.append(f"number {x} is not in the evidence")
    for x in set(re.findall(r"(?<![\w.])\d+(?![\w.])", re.sub(r"\d+\.\d+", " ", prose))):
        if x not in ints_ok:
            errs.append(f"number {x} is not in the evidence")
    return errs


def explain(dataset: str, key: str, pack: dict, force: bool = False, reasoner=None, attempts: int = 3) -> dict:
    """The saved explanation if the evidence did not change, else ask the LLM (checked by code) and save it."""
    h = pack_hash(pack)
    saved = load(dataset).get(key)
    if saved and saved.get("hash") == h and saved.get("status") == "explained" and not force:
        return saved
    if reasoner is None:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        from cyberia.behavior_agent.llm import DayLLM
        reasoner = DayLLM(max_tokens=16384)
    from cyberia.behavior_agent.llm import parse_json
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(pack, ensure_ascii=False, default=str)}]
    last, out = [], None
    for _ in range(attempts):
        try:
            raw, used = reasoner.complete(msgs)
            ans = parse_json(raw)
        except Exception as e:
            last = [str(e)[:200]]; continue
        errs = validate(ans, pack)
        if not errs:
            out = {"status": "explained", **{k: ans[k] for k in ("in_plain_words", "most_likely", "why", "possible_explanations", "what_to_check")},
                   "source": f"llm:{used}"}
            break
        last = errs
        msgs += [{"role": "assistant", "content": raw},
                 {"role": "user", "content": "Your answer was rejected: " + "; ".join(errs[:10]) + ". Answer again with ONE JSON object."}]
    if out is None:
        out = {"status": "not explained", "error": "; ".join(last)[:500]}
    out.update({"hash": h, "version": VERSION, "written": datetime.now().isoformat(timespec="seconds")})
    if out["status"] == "explained":
        with _lock:
            allx = load(dataset); allx[key] = out
            p = path(dataset); tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(allx, indent=1, ensure_ascii=False), encoding="utf-8"); tmp.replace(p)
    return out
