"""Continuous population of simulated employees (default 4), generated DAY BY DAY for all employees together.

Every employee lives one continuous timeline:
* a normal daily routine (behavior_agent/simulate/generator.py: CERT-based habits, sessions, breaks, e-mail, web, USB, files);
* habits that change over time (slow drift of working hours, e-mail and web rates; new sites and contacts appear);
* occasional unusual behaviour that is already part of the routine (cloud visits, personal uploads, job sites, downloads);
* 3–4 scenarios spread over the simulation period, never on the same day, each unfolding over its own days:
    benign unusual episodes  B1_deadline_crunch, B2_vacation, B3_new_project, B4_software_update, B5_travel_shift
    insider attacks          the five CERT r6.2-based scenarios of generator.SCENARIOS (insider employees only)

Time: the population starts `history_days` before today; `advance(now)` generates every day that has begun (all
employees, interleaved) and releases the events whose time has passed. Called in a loop it keeps generating forever:
history first, then live as the clock advances (data_agent/synthetic/population_agent.py). Scenarios are planned inside
`period_days`; after that the employees keep their (drifting) routine.

Labels: role / scenario / step travel in the payload (`_label`, `_scenario`, `_step`, `_synthetic`), exactly like the LLM
generator; the exporter writes them to the labels file and never into the CSV columns the model reads."""
from __future__ import annotations

import argparse
import io
import json
import pickle
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent.simulate.generator import CLOUD_SITES, FIRST, INTERNAL, OTHER_SITES, PARTNER_DOMAINS, PROJECTS, SCENARIOS, Simulator
from data_agent.common.envelope import Event, make_event_id

BENIGN = {
    "B1_deadline_crunch": "5–8 days of a deadline: longer days, more e-mail and file activity, possibly weekend work",
    "B2_vacation": "5–12 days away from the PC, then a catch-up day with many e-mails",
    "B3_new_project": "joins a new project: new folder, new colleagues, partners and web sites from then on (lasting change)",
    "B4_software_update": "1–2 days installing tools: installer downloads from vendor sites, installer files written",
    "B5_travel_shift": "3–5 days working from another time zone: shifted working hours, no breaks, more cloud access",
}
# days a scenario occupies (attacks: generator._attack_days; long ones include their postponement margin)
SPAN = {"S1_leak": 9, "S2_jobsearch_theft": 30, "S3_keylogger": 6, "S4e_email_exfiltration": 34, "S5_cloud_upload": 3,
        "B1_deadline_crunch": 10, "B2_vacation": 14, "B3_new_project": 3, "B4_software_update": 3, "B5_travel_shift": 6}
VENDOR_SITES = ["microsoft.com", "python.org", "adobe.com", "mozilla.org", "zoom.us", "github.com"]
MIN_HISTORY_BEFORE_ATTACK = 25                     # days of normal history before an attack starts
FIRST_SCENARIO_DAY = 7


@dataclass
class Plan:
    scenario: str
    kind: str                                        # "benign" | "attack"
    start_day: int
    days: list = field(default_factory=list)         # benign: affected days; attack: planned step days
    pending: list = field(default_factory=list)      # attack: (k, day) not executed yet
    executed: list = field(default_factory=list)


def plan_scenarios(rng: np.random.Generator, insider: bool, period_days: int) -> list[tuple[str, str, int]]:
    """3–4 scenarios placed one after another with random gaps over the period (never two on the same day).
    Insider: one of them is an attack, starting after MIN_HISTORY_BEFORE_ATTACK days of history."""
    k = int(rng.integers(3, 5))
    for _ in range(200):
        names = list(rng.choice(sorted(BENIGN), k - insider, replace=False))
        kinds = ["benign"] * len(names)
        if insider:
            names.append(str(rng.choice(sorted(SCENARIOS)))); kinds.append("attack")
        order = rng.permutation(len(names))
        names, kinds = [names[i] for i in order], [kinds[i] for i in order]
        spans = [SPAN[n] for n in names]
        free = period_days - FIRST_SCENARIO_DAY - 3 - sum(spans)
        if free < 0:
            continue
        gaps = rng.dirichlet(np.ones(len(names) + 1)) * free
        starts, t = [], FIRST_SCENARIO_DAY
        for g, s in zip(gaps[:-1], spans):
            t += int(g); starts.append(t); t += s
        if all(st >= MIN_HISTORY_BEFORE_ATTACK for st, kd in zip(starts, kinds) if kd == "attack"):
            return list(zip(names, kinds, starts))
    raise ValueError(f"cannot place {k} scenarios in {period_days} days; use a longer period")


class Employee(Simulator):
    """One simulated employee, generated one day at a time (state kept between days)."""

    def __init__(self, seed: int, user: str, pc: str, start: str, plans: list[tuple[str, str, int]], file_profile: str = "windows"):
        super().__init__(seed, days=10 ** 6, start=start, user=user, pc=pc, file_profile=file_profile)
        self.base_logon, self.base_logoff = self.h.logon_center, self.h.logoff_center
        self.projects = list(self.rng.choice(PROJECTS, 3, replace=False))
        self.plans: list[Plan] = []
        for name, kind, start_day in plans:
            p = Plan(name, kind, start_day)
            if kind == "attack":
                self.attack, self.attack_day = name, start_day
                p.days = self._attack_days(); p.pending = list(enumerate(p.days))
                self.attack = self.attack_day = None
            else:
                n = {"B1_deadline_crunch": int(self.rng.integers(5, 9)), "B2_vacation": int(self.rng.integers(5, 13)),
                     "B3_new_project": 3, "B4_software_update": int(self.rng.integers(1, 3)),
                     "B5_travel_shift": int(self.rng.integers(3, 6))}[name]
                p.days = list(range(start_day, start_day + n))
            self.plans.append(p)
        self.shift = 0.0
        self._buf: list[Event] = []
        self._tag = ""

    # ------------------------------------------------------------------ events
    def _emit(self, modality, ts, activity, payload, role="normal", scenario="", step=""):
        self.n += 1
        eid = make_event_id("pop", self.seed, self.user, self.n, modality, ts.isoformat(), activity)
        sc = scenario or self._tag
        ev = Event(event_id=eid, modality=modality, host=self.pc, user=self.user, ts_utc=ts, activity=activity,
                   source=f"sim:population:{self.user}",
                   payload={**payload, "_synthetic": True, "_label": role, "_scenario": sc or "routine", "_step": step})
        self._buf.append(ev)
        return ev

    def _path(self, removable: bool, name=None, ext=None):
        if self.profile == "cert":
            return super()._path(removable, name, ext)
        name, ext = name or self._name(), ext or self._ext()
        w = np.linspace(0.4, 1.0, len(self.projects)); proj = str(self.rng.choice(self.projects, p=w / w.sum()))
        if removable:
            return f"{self.drive}\\Backup\\{proj}\\{name}.{ext}"
        return f"C:\\Users\\{self.user}\\Documents\\{proj}\\{name}.{ext}"

    def _file(self, *a, **k):
        if len(self.known_files) > 400:
            del self.known_files[:100]
        return super()._file(*a, **k)

    # ------------------------------------------------------------------ change over time
    def _drift(self):
        h, rng = self.h, self.rng
        self.shift = float(np.clip(self.shift + rng.normal(0, 1.2), -45, 45))           # working hours move slowly
        h.logon_center, h.logoff_center = self.base_logon + self.shift, self.base_logoff + self.shift
        h.email_rate = float(np.clip(h.email_rate * np.exp(rng.normal(0, 0.015)), 1, 60))
        h.http_other_rate = float(np.clip(h.http_other_rate * np.exp(rng.normal(0, 0.015)), 1, 200))
        if rng.random() < 1 / 14:                                                     # interests change
            new = [s for s in OTHER_SITES if s not in h.sites]
            if new:
                h.sites.append(str(rng.choice(new)))
            if len(h.sites) > 8 and rng.random() < 0.5:
                h.sites.pop(int(rng.integers(len(h.sites))))

    def _benign_today(self, day):
        for p in self.plans:
            if p.kind == "benign" and day in p.days:
                return p
            if p.kind == "benign" and p.scenario == "B2_vacation" and day == p.days[-1] + 1:
                return p                                                              # catch-up day after the leave
        return None

    def _day_habits(self, p: Plan | None, day: int):
        """Habits of the day (a modified copy during an episode; B3 changes the base habits for good)."""
        h, rng = self.h, self.rng
        if p is None:
            return h, False
        s = p.scenario
        if s == "B1_deadline_crunch":
            return replace(h, logoff_center=h.logoff_center + rng.uniform(90, 180), email_rate=h.email_rate * 1.6,
                           p_usb_day=min(0.9, h.p_usb_day * 2.5), file_per_session=h.file_per_session + 2,
                           p_weekend=0.6, p_absent=0.0), False
        if s == "B2_vacation":
            if day in p.days:
                return h, True
            return replace(h, email_rate=h.email_rate * 3, p_absent=0.0), False
        if s == "B3_new_project":
            if day == p.start_day:
                self.projects.append(f"{str(rng.choice(['Project', 'Team', 'Program']))}_{self._name(4).title()}")
                h.sites.extend(str(x) for x in rng.choice([x for x in OTHER_SITES if x not in h.sites] or OTHER_SITES, 3))
                h.colleagues.extend(f"{n}.{self._name(3).lower()}@{INTERNAL}" for n in rng.choice(FIRST, 4))
                h.partners.append(f"{rng.choice(FIRST)}@{rng.choice(PARTNER_DOMAINS)}")
                h.p_usb_day = min(0.6, h.p_usb_day * 1.3); h.email_rate *= 1.2
            return replace(h, email_rate=h.email_rate * 1.4), False
        if s == "B4_software_update":
            return h, False
        if s == "B5_travel_shift":
            off = float(rng.choice([-1, 1]) * rng.uniform(120, 240))
            return replace(h, logon_center=h.logon_center + off, logoff_center=h.logoff_center + off, p_break=0.0,
                           p_cloud_day=0.9, p_absent=0.0), False
        return h, False

    def _software_update(self, day, sessions):
        rng = self.rng
        for t in self._times(sessions, int(rng.integers(1, 4))):
            site = str(rng.choice(VENDOR_SITES)); inst = f"{self._name(6).lower()}_setup.{rng.choice(['exe', 'msi'])}"
            self._http(self._ts(day, t), "WWW Download", site, path=f"download/{inst}")
            path = f"C:\\Users\\{self.user}\\Downloads\\{inst}" if self.profile == "windows" else f"C:\\{self._name(7)}\\{inst}"
            self._file(self._ts(day, t + 0.5), "File Write", False, False, path=path)

    # ------------------------------------------------------------------ one day
    def generate_day(self, day: int) -> list[Event]:
        self._buf = []
        self._drift()
        p = self._benign_today(day)
        self._tag = p.scenario if p else ""
        base = self.h
        day_h, away = self._day_habits(p, day)
        self.h = day_h
        try:
            d = self.start + timedelta(days=day)
            weekday = d.weekday() < 5
            works = (not away) and ((weekday and self.rng.random() > self.h.p_absent) or
                                    (not weekday and self.rng.random() < self.h.p_weekend))
            sessions = self._sessions(day) if works else []
            if sessions:
                self._normal_day(day, sessions)
                if p is not None and p.scenario == "B4_software_update":
                    self._software_update(day, sessions)
            self._tag = ""
            self.h = base
            for a in (q for q in self.plans if q.kind == "attack"):
                while a.pending and a.pending[0][1] <= day:
                    if a.scenario == "S2_jobsearch_theft" and a.pending[0][1] < day:
                        a.pending.pop(0); continue
                    if not sessions and a.scenario != "S1_leak":
                        break
                    k, _ = a.pending.pop(0)
                    self.attack = a.scenario
                    self._attack(day, k, sessions, None)
                    self.attack = None
                    a.executed.append(day)
                    if a.scenario != "S2_jobsearch_theft":
                        break
        finally:
            self.h, self._tag, self.attack = base, "", None
        return sorted(self._buf, key=lambda e: e.ts_utc)


class Population:
    def __init__(self, n_employees: int = 4, seed: int = 2026, start: str | None = None, history_days: int = 60,
                 period_days: int = 120, insiders: int = 2, file_profile: str = "windows", prefix: str = "EMP"):
        if not 0 <= insiders <= n_employees:
            raise ValueError("insiders must be between 0 and n_employees")
        start = start or (datetime.now(timezone.utc).date() - timedelta(days=history_days)).isoformat()
        self.config = {"n_employees": n_employees, "seed": seed, "start": start, "history_days": history_days,
                       "period_days": period_days, "insiders": insiders, "file_profile": file_profile, "prefix": prefix}
        rng = np.random.default_rng(seed)
        is_insider = set(rng.choice(n_employees, insiders, replace=False).tolist()) if insiders else set()
        self.employees: list[Employee] = []
        for i in range(n_employees):
            user, pc = f"{prefix}{i + 1:03d}", f"PC-{prefix}{i + 1:03d}"
            plans = plan_scenarios(rng, i in is_insider, period_days)
            self.employees.append(Employee(seed * 1000 + i, user, pc, start, plans, file_profile))
        addrs = [f"{e.user.lower()}@{INTERNAL}" for e in self.employees]
        for e in self.employees:                                                      # they work in the same company
            e.h.colleagues.extend(a for a in addrs if a != e.addr)
        self.start = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        self.next_day = 0
        self.buffer: list[Event] = []

    def generate_next_day(self) -> None:
        """Day `next_day` for ALL employees (interleaved), then the next day: never one employee's whole timeline at once."""
        evs = [e for emp in self.employees for e in emp.generate_day(self.next_day)]
        self.buffer.extend(evs)
        self.buffer.sort(key=lambda e: e.ts_utc)
        self.next_day += 1

    def advance(self, now: datetime) -> list[Event]:
        """Generate every day that has started by `now`, return the events whose time has passed (kept in order)."""
        while self.start + timedelta(days=self.next_day) <= now:
            self.generate_next_day()
        i = 0
        while i < len(self.buffer) and self.buffer[i].ts_utc <= now:
            i += 1
        out, self.buffer = self.buffer[:i], self.buffer[i:]
        return out

    def schedule(self) -> pd.DataFrame:
        rows = []
        for e in self.employees:
            for p in e.plans:
                d0 = (self.start + timedelta(days=p.start_day)).date()
                rows.append({"user": e.user, "pc": e.pc, "scenario": p.scenario, "kind": p.kind, "start_day": p.start_day,
                             "start_date": d0.isoformat(), "planned_days": len(p.days),
                             "description": BENIGN.get(p.scenario) or SCENARIOS.get(p.scenario)})
        return pd.DataFrame(rows).sort_values(["user", "start_day"]).reset_index(drop=True)

    # ------------------------------------------------------------------ persistence (resume after a restart)
    def save(self, path: str | Path) -> None:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(pickle.dumps(self))
        tmp.replace(path)

    @staticmethod
    def load(path: str | Path) -> "Population":
        data = Path(path).read_bytes()                          # our own state file only
        try:
            return pickle.loads(data)
        except ModuleNotFoundError:
            # state saved before the folder restructure (cyberia -> behavior_agent, ...)
            return _RenamingUnpickler(io.BytesIO(data)).load()
        except (ValueError, TypeError) as exc:
            if "BitGenerator" not in str(exc) and "state must be a dict" not in str(exc):
                raise
            # state saved by a different numpy major version (e.g. numpy 2.x file read by numpy 1.26): the random
            # generators are pickled differently; rebuild them with the same internal state (timelines continue)
            return _NumpyCompatUnpickler(io.BytesIO(data)).load()


_COMPAT_BITGEN: dict = {}


def _compat_bitgen_class(cls):
    """Subclass of a numpy BitGenerator that accepts both pickled state layouts: numpy 1.x (state dict) and
    numpy 2.x ((state dict, seed sequence)). Re-pickled, it is written in the running numpy's own format."""
    if cls not in _COMPAT_BITGEN:
        def __setstate__(self, state):
            self.state = state[0] if isinstance(state, tuple) else state
        _COMPAT_BITGEN[cls] = type(cls.__name__, (cls,), {"__setstate__": __setstate__})
    return _COMPAT_BITGEN[cls]


# old package -> new package (2026-12-21 restructure), for state files saved before it
_RENAMED_PACKAGES = {"cyberia": "behavior_agent", "shared": "data_agent.common", "collectors": "data_agent.collectors",
                     "agent": "data_agent.synthetic", "server": "data_agent.server", "export": "data_agent.export"}


class _RenamingUnpickler(pickle.Unpickler):
    """Reads state files saved before the folder restructure: old package names -> new ones."""

    def find_class(self, module, name):
        top, _, rest = module.partition(".")
        if top in _RENAMED_PACKAGES:
            module = _RENAMED_PACKAGES[top] + ("." + rest if rest else "")
        return super().find_class(module, name)


class _NumpyCompatUnpickler(_RenamingUnpickler):
    """numpy 2 pickles Generator / BitGenerator with the class object instead of its name and a tuple state;
    numpy 1.26's constructors reject both. Only these two numpy constructors are replaced. Also maps the old package
    package names of state files saved before the folder restructure (_RENAMED_PACKAGES)."""

    def find_class(self, module, name):
        obj = super().find_class(module, name)
        if module != "numpy.random._pickle" or name not in ("__bit_generator_ctor", "__generator_ctor"):
            return obj
        from numpy.random.bit_generator import BitGenerator

        def bitgen(arg="MT19937"):
            return _compat_bitgen_class(arg if isinstance(arg, type) else getattr(np.random, arg))()

        if name == "__bit_generator_ctor":
            return bitgen

        def generator(arg="MT19937", bit_generator_ctor=None):
            return np.random.Generator(arg if isinstance(arg, BitGenerator) else bitgen(arg))
        return generator


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--employees", type=int, default=4); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--history-days", type=int, default=60); ap.add_argument("--period-days", type=int, default=120)
    ap.add_argument("--insiders", type=int, default=2); ap.add_argument("--start")
    ap.add_argument("--state", default="data/population_state.pkl")
    a = ap.parse_args()
    p = Population.load(a.state) if Path(a.state).exists() else Population(a.employees, a.seed, a.start, a.history_days,
                                                                            a.period_days, a.insiders)
    print(json.dumps(p.config, indent=1)); print(p.schedule().to_string(index=False))
    print(f"next day to generate: {(p.start + timedelta(days=p.next_day)).date()} | buffered events: {len(p.buffer)}")


if __name__ == "__main__":
    main()
