"""Identity of the dynamic scenario agent (LLM generator).

The generator is a separate synthetic employee (default SYNTH01@PC-SYNTH01). It must never produce an event attributed
to a monitored person or machine: the account the real collectors run under on this PC (USER@SARTHARION in the lab),
the PC itself, and any account in the collectors' user map. Python controls the identity; the LLM only writes free
text (paths, e-mail addresses), so that text is normalised to the synthetic employee and checked before publishing.
"""
from __future__ import annotations

import getpass
import json
import re
from pathlib import Path

DEFAULT_USER, DEFAULT_PC = "SYNTH01", "PC-SYNTH01"
DEFAULT_EMAIL_DOMAIN = "company.com"
SHARED_PROFILES = {"PUBLIC", "DEFAULT", "DEFAULT USER", "ALL USERS"}
PROFILE_RX = re.compile(r"(\\Users\\)([^\\]+)(?=\\|$)", re.I)


def reserved_identities(cfg, agentic_cfg: dict | None = None) -> tuple[set[str], set[str]]:
    """Accounts and PCs observed by the real collectors on this machine (upper case)."""
    users = {getpass.getuser().upper()}
    hosts = {str(getattr(cfg, "host", "") or "").upper()} - {""}
    if getattr(cfg, "user_map_path", None):
        try:
            m = json.loads(Path(cfg.user_map_path).read_text(encoding="utf-8"))
            users |= {str(k).upper() for k in m} | {str(v).upper() for v in m.values()}
        except (OSError, ValueError):
            pass
    extra = (agentic_cfg or {}).get("reserved_users", [])
    users |= {str(u).upper() for u in extra}
    return users - {""}, hosts


def check_synthetic_identity(user: str, pc: str, reserved_users, reserved_hosts) -> None:
    u, p = (user or "").strip().upper(), (pc or "").strip().upper()
    if not u or not p:
        raise ValueError("synthetic_user and synthetic_pc must be set")
    if u in reserved_users:
        raise ValueError(f"synthetic_user {u} is a monitored account; use a separate synthetic employee (e.g. {DEFAULT_USER})")
    if p in reserved_hosts:
        raise ValueError(f"synthetic_pc {p} is a monitored PC; use a separate synthetic PC (e.g. {DEFAULT_PC})")


def _mail_rx(names) -> re.Pattern | None:
    names = sorted({n for n in names if n}, key=len, reverse=True)
    if not names:
        return None
    return re.compile(r"(?<![\w.+-])(?:" + "|".join(map(re.escape, names)) + r")@", re.I)


def normalise_plan(plan: dict, user: str, reserved_users=(), email_domain: str = DEFAULT_EMAIL_DOMAIN) -> dict:
    """Make the LLM's free text belong to the synthetic employee:
    * a personal profile folder (\\Users\\<name>\\) is the synthetic employee's own,
    * the sender of email_send and the recipient of email_receive is the synthetic employee,
    * any other mention of a monitored account's mailbox becomes the synthetic employee's."""
    own_mail = f"{user.lower()}@{email_domain}"
    mail_rx = _mail_rx(reserved_users)

    def fix(s: str) -> str:
        s = PROFILE_RX.sub(lambda m: m.group(0) if m.group(2).upper() in SHARED_PROFILES else m.group(1) + user, s)
        return mail_rx.sub(user.lower() + "@", s) if mail_rx else s

    for step in plan.get("steps", []) or []:
        d = step.get("details") if isinstance(step, dict) else None
        if not isinstance(d, dict):
            continue
        for k, v in list(d.items()):
            if isinstance(v, str):
                d[k] = fix(v)
        if step.get("action") == "email_send":
            d["from_addr"] = own_mail
        elif step.get("action") == "email_receive":
            d["to"] = own_mail
    return plan


def identity_violations(events, reserved_users, reserved_hosts) -> list[str]:
    """Events that would be attributed to (or name) a monitored account or PC. Empty list = safe to publish."""
    ru = {u.upper() for u in reserved_users}
    rh = {h.upper() for h in reserved_hosts}
    mail_rx = _mail_rx(ru)
    out = []

    def strings(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for k, v in x.items():
                if not str(k).startswith("_"):
                    yield from strings(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                yield from strings(v)

    for e in events:
        if e.user.upper() in ru or e.host.upper() in rh:
            out.append(f"{e.event_id}: attributed to {e.user}@{e.host}")
            continue
        for s in strings(e.payload):
            if any(m.group(2).upper() in ru for m in PROFILE_RX.finditer(s)) or (mail_rx and mail_rx.search(s)):
                out.append(f"{e.event_id}: payload names a monitored account: {s}")
                break
    return out
