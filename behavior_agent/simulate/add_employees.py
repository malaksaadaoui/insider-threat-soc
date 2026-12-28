"""Add simulated employees with a long history (default: 2 employees, 90 days ending yesterday) to the shared event store.

Why: the live population only started on 2026-10-05 and the real users have a few days, so the agent's behaviour over a
long period (personal cards, quarantine, ranking) cannot be checked. This writes complete timelines in one go:

    python -m behavior_agent.simulate.add_employees                    # set v1: EMP005 (honest) + EMP006 (insider), 90 days
    python -m behavior_agent.simulate.add_employees --set v2           # set v2: EMP007-EMP011, 120 days (long and slow behaviour)
    python -m behavior_agent.simulate.add_employees --set v3           # set v3: OMAR, MALEK (insiders), RAMI (honest), 150 days
    python -m behavior_agent.simulate.add_employees --dry-run          # only print the plan

EMP005  honest:  normal routine + a vacation (day 30) + a deadline crunch (day 70)
EMP006  insider: normal routine + a new project (day 20) + travel (day 45) + S1_leak attack from day 78
        (a night session, files read from a USB device and uploaded to a leak site; CERT r6.2 scenario 1)

Set v2 (120 days): behaviour that unfolds over weeks, and over minutes-to-hours sequences
EMP007  insider: vacation (day 30) + S2_jobsearch_theft from day 80 (CERT r6.2 scenario 2: 4 weeks of job search and
        recruiter e-mails, USB copies from the second week, uploads to a competitor)
EMP008  insider: deadline crunch (day 40) + S4e_email_exfiltration from day 78 (documents e-mailed to a personal address on
        9 days spread over about 5 weeks)
EMP009  insider: travel (day 35) + L1_slow_jobsearch from day 60: job-site visits and recruiter e-mails that GROW slowly over
        5 weeks (about 1 visit a day at the start, about 9 at the end), then in the 6th week documents opened and uploaded to
        a cloud storage site within the hour
EMP010  insider: software update (day 25) + L2_slow_hoarding from day 55: copies of company files to USB that grow slowly
        over 7 weeks (rare and small at the start, frequent at the end), never one big day
EMP011  honest:  new project (day 60, a lasting change of habits) + deadline crunch (day 95)
Set v3 (150 days, about 5 months; the risk thresholds were chosen BEFORE these employees existed). The administrator
asked for CLEAR insiders (2026-12-08): their attacks are deliberately loud, so this checks that obvious theft is noticed,
not that subtle theft is.
OMAR    insider: travel (day 35) + L3_night_hoarding from day 100 for 3 weeks: night sessions after his own working hours,
        a USB key never seen before, 30-90 company files copied per night, uploads to cloud storage every other night,
        documents e-mailed to a personal address twice a week
MALEK   insider: software update (day 40) + S3_keylogger from day 100 (keylogger downloaded, copied to USB, mass e-mail,
        logs copied back) + L4_exfiltration_burst from day 125 for 5 working days: 10-20 documents opened, copied to a
        new USB key, 15-40 uploads to cloud storage in a few minutes, e-mails with attachments to a personal address
RAMI    honest:  deadline crunch (day 40) + vacation (day 75) + new project (day 110, a lasting change of habits)
The slow scenarios are random (Poisson counts, random days off), placed relative to each employee's own sessions, and
written without looking at the model or its limits.

The events take the same path as every other simulated employee (Event -> raw_events.db -> export -> pipeline). The
ground truth (which days are scenarios) is written to data/sim/added_employees/ only; the pipeline never reads it.
The database is copied to raw_events.db.bak-<time> before anything is written. Event ids are deterministic, so running
the script twice adds nothing new."""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from behavior_agent import artifacts
from behavior_agent.simulate.generator import INTERNAL, SCENARIOS
from behavior_agent.simulate.population import BENIGN, Employee

ROOT = artifacts.ROOT
SETS = {
    "v1": {"days": 90, "seed": 5005, "out": "added_employees", "plans": {
        "EMP005": [("B2_vacation", "benign", 30), ("B1_deadline_crunch", "benign", 70)],
        "EMP006": [("B3_new_project", "benign", 20), ("B5_travel_shift", "benign", 45), ("S1_leak", "attack", 78)]}},
    "v2": {"days": 120, "seed": 7007, "out": "added_employees_v2", "plans": {
        "EMP007": [("B2_vacation", "benign", 30), ("S2_jobsearch_theft", "attack", 80)],
        "EMP008": [("B1_deadline_crunch", "benign", 40), ("S4e_email_exfiltration", "attack", 78)],
        "EMP009": [("B5_travel_shift", "benign", 35), ("L1_slow_jobsearch", "slow", 60)],
        "EMP010": [("B4_software_update", "benign", 25), ("L2_slow_hoarding", "slow", 55)],
        "EMP011": [("B3_new_project", "benign", 60), ("B1_deadline_crunch", "benign", 95)]}},
    "v3": {"days": 150, "seed": 9009, "out": "added_employees_v3", "plans": {
        "OMAR": [("B5_travel_shift", "benign", 35), ("L3_night_hoarding", "slow", 100)],
        "MALEK": [("B4_software_update", "benign", 40), ("S3_keylogger", "attack", 100), ("L4_exfiltration_burst", "slow", 125)],
        "RAMI": [("B1_deadline_crunch", "benign", 40), ("B2_vacation", "benign", 75), ("B3_new_project", "benign", 110)]}},
    # The presentation company (python -m behavior_agent.simulate.demo_reset): 20 employees over 150 days, NORMAL >>
    # SUSPICIOUS. 17 honest employees, most with ordinary changes (several in the last weeks, to test false alarms), and
    # 3 insiders whose attacks end in the last two weeks: a slow night-time hoarder, a job-search thief, a fast burst.
    "demo": {"days": 150, "seed": 2027, "out": "demo_company", "plans": {
        "SARA": [("B2_vacation", "benign", 40), ("B1_deadline_crunch", "benign", 132)],
        "YOUSSEF": [("B3_new_project", "benign", 70)],
        "LINA": [("B5_travel_shift", "benign", 55), ("B5_travel_shift", "benign", 138)],
        "KARIM": [("B4_software_update", "benign", 90), ("B1_deadline_crunch", "benign", 140)],
        "NOUR": [("B2_vacation", "benign", 100)],
        "ADAM": [],
        "INES": [("B1_deadline_crunch", "benign", 60), ("B3_new_project", "benign", 128)],
        "HAMZA": [("B4_software_update", "benign", 136)],
        "SALMA": [("B2_vacation", "benign", 125)],
        "MEHDI": [("B5_travel_shift", "benign", 80)],
        "RANIA": [],
        "ZAKARIA": [("B1_deadline_crunch", "benign", 110), ("B2_vacation", "benign", 141)],
        "AMINA": [("B3_new_project", "benign", 45)],
        "NADIA": [("B4_software_update", "benign", 30), ("B5_travel_shift", "benign", 134)],
        "BILEL": [],
        "HIBA": [("B2_vacation", "benign", 65), ("B1_deadline_crunch", "benign", 120)],
        "SAMI": [("B3_new_project", "benign", 95), ("B4_software_update", "benign", 143)],
        "WALID": [("B5_travel_shift", "benign", 40), ("L3_night_hoarding", "slow", 122)],
        "SOFIA": [("B2_vacation", "benign", 50), ("S2_jobsearch_theft", "attack", 112)],
        "TAREK": [("B4_software_update", "benign", 60), ("L4_exfiltration_burst", "slow", 136)]}},
}
SLOW = {
    "L1_slow_jobsearch": ("job-site visits and recruiter e-mails growing over 5 weeks, then documents opened and uploaded "
                          "to cloud storage within the hour (6th week)", 42),
    "L2_slow_hoarding": "copies of company files to USB growing slowly over 7 weeks, never one big day",
    "L3_night_hoarding": "3 weeks of night sessions: new USB key, 30-90 files copied per night, cloud uploads, documents "
                         "e-mailed to a personal address",
    "L4_exfiltration_burst": "5 working days: documents opened, copied to a new USB key, 15-40 cloud uploads in minutes, "
                             "e-mails with attachments to a personal address",
}
SLOW_DAYS = {"L1_slow_jobsearch": 42, "L2_slow_hoarding": 49, "L3_night_hoarding": 21, "L4_exfiltration_burst": 7}


class SlowEmployee(Employee):
    """An Employee whose routine also carries a slow scenario (behaviour that grows over weeks)."""

    def __init__(self, seed, user, pc, start, plans, file_profile="windows"):
        super().__init__(seed, user, pc, start, [p for p in plans if p[1] != "slow"], file_profile)
        self.slow = [(n, d0) for n, k, d0 in plans if k == "slow"]
        self.slow_executed = {n: [] for n, _ in self.slow}
        self._last_sessions = []
        from behavior_agent.simulate.generator import CLOUD_SITES
        self.cloud = str(self.rng.choice(CLOUD_SITES))

    def _sessions(self, day):
        s = super()._sessions(day)
        self._last_sessions = s
        return s

    def generate_day(self, day):
        self._last_sessions = []
        evs = super().generate_day(day)
        sessions, extra = self._last_sessions, []
        self._buf = []
        for name, d0 in self.slow:
            k = day - d0
            if sessions and 0 <= k < SLOW_DAYS[name]:
                if self._slow_step(name, day, k, sessions):
                    self.slow_executed[name].append(day)
        extra = self._buf
        self._buf = []
        return sorted(evs + extra, key=lambda e: e.ts_utc)

    def _new_usb(self, day, t, activity, scenario):
        """A USB key this employee has never used (its own serial), for the clear insider scenarios."""
        return self._emit("device", self._ts(day, t), activity, {"drive": "F:", "drive_type": 2, "volume_name": "KINGSTON",
                          "volume_serial": f"{(self.seed * 7919) % 0xFFFFFFFF:08X}", "removable": True, "interface": "USB"},
                          "attack_context", scenario, "new USB key")

    def _slow_step(self, name, day, k, sessions) -> bool:
        from behavior_agent.simulate.generator import JOB_SITES
        rng, did = self.rng, False
        if name == "L1_slow_jobsearch":
            f = min(1.0, k / 35)                                     # progress of the drift: 0 -> 1 over 5 weeks
            if rng.random() < 0.5 + 0.4 * f:
                for t in self._times(sessions, int(rng.poisson(1 + 8 * f))):
                    self._http(self._ts(day, t), "WWW Visit", str(rng.choice(JOB_SITES + ["careers.competitor-corp.com"])),
                               "attack_context", name, "job search"); did = True
            if rng.random() < 0.05 + 0.25 * f:
                (t,) = self._times(sessions, 1)
                self._email(self._ts(day, t), True, ["recruiter@competitor-corp.com"], role="attack_context", scenario=name,
                            step="recruiter"); did = True
            if k >= 35 and rng.random() < 0.5:                       # 6th week: open documents, then upload them
                a, b = max(sessions, key=lambda x: x[1] - x[0])
                t = float(rng.uniform(a + 5, max(a + 6, b - 80)))
                for _ in range(int(rng.integers(3, 7))):
                    t += rng.uniform(1, 5)
                    self._file(self._ts(day, t), "File Open", False, False, path=self._path(False), role="attack_context",
                               scenario=name, step="open documents")
                t += rng.uniform(10, 40)
                for _ in range(int(rng.integers(1, 4))):
                    t += rng.uniform(0.5, 4)
                    self._http(self._ts(day, t), "WWW Upload", self.cloud, "malicious", name, "upload to cloud storage")
                did = True
        elif name == "L3_night_hoarding":
            if rng.random() < 0.85:
                h = self.h
                start = max(sessions[-1][1] + 150, h.logoff_center + rng.uniform(200, 330))     # after HIS OWN working hours
                self._emit("logon", self._ts(day, start), "Logon", {"logon_type": 2}, "attack_context", name, "night logon")
                t = start + rng.uniform(3, 10)
                self._new_usb(day, t, "Connect", name)
                for _ in range(int(rng.integers(30, 91))):
                    t += rng.uniform(0.1, 0.8)
                    self._file(self._ts(day, t), "File Copy", True, False, path=self._path(False), role="malicious",
                               scenario=name, step="copy company files to a new USB key at night")
                t += rng.uniform(1, 4)
                self._new_usb(day, t, "Disconnect", name)
                if k % 2 == 0:
                    for _ in range(int(rng.integers(5, 13))):
                        t += rng.uniform(0.2, 1.5)
                        self._http(self._ts(day, t), "WWW Upload", self.cloud, "malicious", name, "upload to cloud storage at night")
                if k % 4 in (1, 3):
                    for _ in range(int(rng.integers(2, 5))):
                        t += rng.uniform(0.5, 3)
                        atts = [self._path(False).split("\\")[-1] for _ in range(int(rng.integers(2, 6)))]
                        self._email(self._ts(day, t), True, [f"{self.user.lower()}.private@personal-mail.com"], attachments=atts,
                                    size=int(rng.uniform(2e6, 12e6)), role="malicious", scenario=name, step="e-mail documents to personal address")
                self._emit("logon", self._ts(day, t + rng.uniform(2, 8)), "Logoff", {"logon_type": 2}, "attack_context", name, "night logoff")
                did = True
        elif name == "L4_exfiltration_burst":
            a, b = max(sessions, key=lambda x: x[1] - x[0])
            t = float(rng.uniform(a + 10, max(a + 11, b - 120)))
            for _ in range(int(rng.integers(10, 21))):
                t += rng.uniform(0.3, 2)
                self._file(self._ts(day, t), "File Open", False, False, path=self._path(False), role="attack_context",
                           scenario=name, step="open documents")
            t += rng.uniform(2, 6)
            self._new_usb(day, t, "Connect", name)
            for _ in range(int(rng.integers(20, 51))):
                t += rng.uniform(0.1, 0.6)
                self._file(self._ts(day, t), "File Copy", True, False, path=self._path(False), role="malicious",
                           scenario=name, step="copy documents to a new USB key")
            t += rng.uniform(1, 3)
            self._new_usb(day, t, "Disconnect", name)
            for _ in range(int(rng.integers(15, 41))):
                t += rng.uniform(0.05, 0.5)
                self._http(self._ts(day, t), "WWW Upload", self.cloud, "malicious", name, "upload to cloud storage")
            for _ in range(int(rng.integers(2, 5))):
                t += rng.uniform(0.5, 3)
                atts = [self._path(False).split("\\")[-1] for _ in range(int(rng.integers(2, 6)))]
                self._email(self._ts(day, t), True, [f"{self.user.lower()}.private@personal-mail.com"], attachments=atts,
                            size=int(rng.uniform(2e6, 12e6)), role="malicious", scenario=name, step="e-mail documents to personal address")
            did = True
        elif name == "L2_slow_hoarding":
            f = min(1.0, k / 49)
            if rng.random() < 0.15 + 0.5 * f:
                n = 1 + int(rng.poisson(4 * f))
                did = bool(self._usb_session(day, sessions, n, "malicious", "attack_context", name, "copy to USB",
                                             activity=("File Copy", True, False)))
        return did


def build(days: int, end: date, seed: int, plans_by_user: dict) -> tuple[list, pd.DataFrame, list[dict]]:
    start = (end - timedelta(days=days - 1)).isoformat()
    emps = [SlowEmployee(seed * 1000 + i, u, f"PC-{u}", start, plans, "windows") for i, (u, plans) in enumerate(plans_by_user.items())]
    colleagues = [f"emp{i:03d}@{INTERNAL}" for i in range(1, 12)]
    for e in emps:
        e.h.colleagues.extend(a for a in colleagues if a != e.addr)
    events = []
    for d in range(days):                                   # day by day, all employees interleaved (like the population)
        for e in emps:
            events.extend(e.generate_day(d))
    events.sort(key=lambda e: e.ts_utc)
    t0 = datetime.fromisoformat(start).date()
    plan_rows = []
    for e in emps:
        for p in e.plans:
            ds = [(t0 + timedelta(days=x)).isoformat() for x in p.days]
            plan_rows.append({"user": e.user, "scenario": p.scenario, "kind": p.kind, "start": ds[0] if ds else "",
                              "days": ds, "executed_steps": len(p.executed),
                              "description": BENIGN.get(p.scenario) or SCENARIOS.get(p.scenario)})
        for name, d0 in e.slow:
            ds = [(t0 + timedelta(days=x)).isoformat() for x in e.slow_executed[name]]
            plan_rows.append({"user": e.user, "scenario": name, "kind": "attack (slow)", "start": (t0 + timedelta(days=d0)).isoformat(),
                              "days": ds, "executed_steps": len(ds), "description": SLOW[name] if isinstance(SLOW[name], str) else SLOW[name][0]})
    truth = pd.DataFrame([{"event_id": ev.event_id, "user": ev.user, "ts_utc": ev.ts_utc.isoformat(), "modality": ev.modality,
                           "activity": ev.activity, "label": ev.payload.get("_label"), "scenario": ev.payload.get("_scenario"),
                           "step": ev.payload.get("_step")} for ev in events])
    return events, truth, plan_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=sorted(SETS), default="v1")
    ap.add_argument("--days", type=int, help="length of the timelines (default: the set's)")
    ap.add_argument("--end", default=(date.today() - timedelta(days=1)).isoformat(), help="last day (default: yesterday)")
    ap.add_argument("--db", default=str(ROOT / "data" / "raw_events.db"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    S = SETS[a.set]; a.days = a.days or S["days"]
    events, truth, plans = build(a.days, date.fromisoformat(a.end), S["seed"], S["plans"])
    summary = truth.groupby(["user", "modality"]).size().unstack(fill_value=0)
    print(f"{len(events)} events, {truth['ts_utc'].min()[:10]} -> {truth['ts_utc'].max()[:10]}\n{summary}")
    for p in plans:
        print(f"  {p['user']}  {p['kind']:13s} {p['scenario']:22s} days {', '.join(p['days'][:3])}{' ...' if len(p['days']) > 3 else ''}"
              f"  ({len(p['days'])} days)")
    if a.dry_run:
        return
    db = Path(a.db)
    if db.exists():
        con = sqlite3.connect(str(db)); con.execute("PRAGMA wal_checkpoint(FULL)"); con.close()
        bak = db.with_name(f"{db.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
        shutil.copy2(db, bak); print("backup:", bak)
    from data_agent.server.store import Store
    st = Store(db); n = st.insert_events(events); st.close()
    out = ROOT / "data" / "sim" / S["out"]; out.mkdir(parents=True, exist_ok=True)
    truth.to_csv(out / "truth_events.csv", index=False)
    (out / "plan.json").write_text(json.dumps({"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                               "set": a.set, "days": a.days, "end": a.end, "seed": S["seed"], "plans": plans}, indent=1), encoding="utf-8")
    print(f"inserted {n} new events into {db}; ground truth in {out}")


if __name__ == "__main__":
    main()
