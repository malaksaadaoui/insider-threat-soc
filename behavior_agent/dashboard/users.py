"""Dashboard accounts: config/dashboard_users.json (passwords stored as salted PBKDF2-SHA256 hashes, never in clear).

    uv run python -m behavior_agent.dashboard.users add admin            # asks for the password (twice)
    uv run python -m behavior_agent.dashboard.users add admin --password "..."   # non-interactive
    uv run python -m behavior_agent.dashboard.users passwd admin         # change a password
    uv run python -m behavior_agent.dashboard.users remove admin
    uv run python -m behavior_agent.dashboard.users list

The name an analyst signs in with is recorded with every decision (approve, reject, close a case)."""
from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import datetime
from pathlib import Path

from behavior_agent import artifacts

PATH = artifacts.ROOT / "config" / "dashboard_users.json"
ITERATIONS = 200_000
MIN_LENGTH = 8
NAME = re.compile(r"^[A-Za-z0-9._-]{2,40}$")


def _hash(password: str, salt: bytes, iterations: int = ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()


def load(path: Path = PATH) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("users", {}) if Path(path).exists() else {}
    except Exception:
        return {}


def save(users: dict, path: Path = PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps({"_about": "CYBERIA dashboard accounts (PBKDF2-SHA256 hashes). Manage with: "
                                         "uv run python -m behavior_agent.dashboard.users", "users": users}, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def set_password(name: str, password: str, path: Path = PATH, display: str | None = None) -> None:
    if not NAME.match(name):
        raise ValueError("name: 2-40 letters, digits, '.', '_' or '-'")
    if len(password) < MIN_LENGTH:
        raise ValueError(f"password: at least {MIN_LENGTH} characters")
    users = load(path)
    salt = secrets.token_bytes(16)
    old = users.get(name, {})
    users[name] = {"salt": salt.hex(), "hash": _hash(password, salt), "iterations": ITERATIONS,
                   "display": display or old.get("display") or name, "created": old.get("created") or datetime.now().isoformat(timespec="seconds"),
                   "changed": datetime.now().isoformat(timespec="seconds")}
    save(users, path)


def verify(name: str, password: str, users: dict) -> bool:
    u = users.get(name)
    if not u:
        _hash(password, b"\0" * 16)                        # same time whether or not the account exists
        return False
    return hmac.compare_digest(_hash(password, bytes.fromhex(u["salt"]), int(u.get("iterations", ITERATIONS))), u["hash"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("add", "passwd"):
        p = sub.add_parser(c); p.add_argument("name"); p.add_argument("--password"); p.add_argument("--display")
    sub.add_parser("remove").add_argument("name")
    sub.add_parser("list")
    a = ap.parse_args()
    users = load()
    if a.cmd == "list":
        for n, u in sorted(users.items()):
            print(f"{n:20} {u.get('display', n):25} created {u.get('created', '?')[:10]}  changed {u.get('changed', '?')[:10]}")
        print(f"{len(users)} account(s) in {PATH.relative_to(artifacts.ROOT)}")
        return
    if a.cmd == "remove":
        if users.pop(a.name, None) is None:
            raise SystemExit(f"no account {a.name}")
        save(users); print(f"removed {a.name}"); return
    if a.cmd == "add" and a.name in users:
        raise SystemExit(f"{a.name} exists: use passwd to change the password")
    if a.cmd == "passwd" and a.name not in users:
        raise SystemExit(f"no account {a.name}: use add")
    pw = a.password
    if pw is None:
        pw = getpass.getpass(f"password for {a.name}: ")
        if pw != getpass.getpass("again: "):
            raise SystemExit("the two passwords differ")
    try:
        set_password(a.name, pw, display=a.display)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"{'added' if a.cmd == 'add' else 'password changed for'} {a.name}")


if __name__ == "__main__":
    main()
