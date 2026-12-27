"""Reproducible timeline of ONE employee (USER@SARTHARION by default): normal activity every day, attack activity injected
into that same timeline after a normal-history period.

Design rules (each one is checked by tests/test_behavior_agent_simulate.py):
* one identity: every event has the same user and PC;
* sessions are coherent: Logon < Logoff, sessions never overlap, no Logoff without an open session;
* every non-authentication event happens inside a session; file events on removable media happen inside a device session;
* attacks reuse the employee's own sessions (or open their own, non-overlapping session) - they are not separate timelines;
* habits are personal: drawn once per seed around CERT population values (reference.py), never copied from a CERT user;
* ground truth is returned separately (truth table) and is NEVER written into the events: the payload carries only the
  `_synthetic` flag used by the exporter to keep synthetic data apart from real data.

Ground-truth roles
  normal          background activity of the employee
  attack_context  part of the attack but not harmful by itself (attack-session logon/logoff, device connect/disconnect,
                  job-search browsing, opening the files that are then exfiltrated, messages to a recruiter)
  malicious       the harmful actions (copies to removable media, uploads to a leak/cloud/competitor site, keylogger download
                  and transfer, mass e-mail, e-mails with stolen attachments to a personal address)
CERT r6.2 answer files label both kinds of attack events; the evaluation reports both conventions."""
from __future__ import annotations

import string
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from behavior_agent.simulate import reference as R
from data_agent.common.envelope import Event, make_event_id

SCENARIOS = {
    "S1_leak": "after its own working pattern, the employee opens a night session, reads files from a USB device and uploads "
               "them to a leak site (CERT r6.2 scenario 1)",
    "S2_jobsearch_theft": "job-search browsing and recruiter messages for four weeks, then far more USB sessions than usual with "
                          "copies of company documents to removable media and uploads to a competitor (CERT r6.2 scenario 2)",
    "S3_keylogger": "downloads a keylogger, copies it to a USB device, sends a mass e-mail, copies collected logs back "
                    "(CERT r6.2 scenario 3, adapted to one PC: the supervisor's machine is not simulated)",
    "S4e_email_exfiltration": "opens documents at the end of sessions and e-mails them as attachments to a personal address "
                              "(CERT r6.2 scenario 4, adapted to one PC: the other user's machine is not simulated)",
    "S5_cloud_upload": "uploads documents to a cloud storage site in one burst (CERT r6.2 scenario 5)",
}
INTERNAL = "company.com"
OTHER_SITES = ["intranet.company.com", "wikipedia.org", "stackoverflow.com", "github.com", "office.com", "bbc.com", "reuters.com",
               "weather.com", "maps.google.com", "translate.google.com", "python.org", "microsoft.com", "w3schools.com",
               "news.ycombinator.com", "medium.com", "nytimes.com", "lemonde.fr", "amazon.com", "booking.com", "youtube.com",
               "zoom.us", "slack.com", "atlassian.net", "salesforce.com", "adobe.com", "apple.com", "mozilla.org", "who.int"]
CLOUD_SITES = ["dropbox.com", "drive.google.com", "onedrive.live.com", "wetransfer.com", "box.com"]
JOB_SITES = ["linkedin.com", "indeed.com", "glassdoor.com", "monster.com"]
FIRST = ["amina", "youssef", "sara", "karim", "lina", "omar", "nadia", "rachid", "ines", "hamza", "salma", "mehdi", "leila",
         "adam", "rania", "yassine", "meriem", "anas", "hiba", "walid", "dounia", "ilyas", "kenza", "zakaria", "imane"]
PARTNER_DOMAINS = ["partner-logistics.com", "supplier-tech.net", "client-industries.com", "audit-firm.org", "bank-services.com",
                   "consulting-group.com"]
WORDS = ["report", "budget", "contract", "minutes", "plan", "forecast", "invoice", "policy", "design", "roadmap", "review", "specs"]
PROJECTS = ["Alpha", "Orion", "Helios", "Atlas", "Nova", "Vega"]


@dataclass
class Habits:
    """Personal parameters of the simulated employee (drawn once per seed)."""
    logon_center: float
    logon_sd: float
    logoff_center: float
    logoff_sd: float
    p_break: float
    break_center: float
    p_absent: float
    p_weekend: float
    email_rate: float
    p_send: float
    p_external: float
    http_other_rate: float
    p_cloud_day: float
    p_job_day: float
    p_download_day: float
    p_upload_day: float
    p_usb_day: float
    file_per_session: float
    colleagues: list = field(default_factory=list)
    partners: list = field(default_factory=list)
    sites: list = field(default_factory=list)
    cloud: list = field(default_factory=list)


def draw_habits(rng: np.random.Generator) -> Habits:
    mad2sd = 1.4826
    return Habits(
        logon_center=float(rng.normal(R.LOGON_RANK1_MINUTE, 35)), logon_sd=float(rng.uniform(0.5, 1.5) * R.LOGON_RANK1_MAD * mad2sd),
        logoff_center=float(rng.normal(R.LOGOFF_RANK1_MINUTE, 35)), logoff_sd=float(rng.uniform(0.4, 1.0) * R.LOGOFF_RANK1_MAD * mad2sd),
        p_break=float(np.clip(rng.normal(R.SECOND_LOGON_SHARE, 0.1), 0.05, 0.6)),
        break_center=float(rng.normal(R.SECOND_LOGON_MINUTE - 45, 15)),
        p_absent=float(rng.uniform(0.02, 0.08)), p_weekend=float(rng.uniform(0.0, 0.06)),
        email_rate=R.lognormal_from_log1p_mean(rng, R.EMAIL_PER_DAY_LOG1P, 0.4),
        p_send=float(np.clip(rng.normal(R.EMAIL_SEND_SHARE, 0.08), 0.1, 0.7)),
        p_external=float(np.clip(rng.normal(R.EMAIL_EXTERNAL_SHARE, 0.12), 0.05, 0.8)),
        http_other_rate=R.lognormal_from_log1p_mean(rng, R.HTTP_REQ_PER_TOKEN_LOG1P, 0.4),
        p_cloud_day=float(rng.uniform(0.05, 0.35)), p_job_day=float(rng.uniform(0.0, 0.25)),
        p_download_day=float(rng.uniform(0.02, 0.12)), p_upload_day=float(rng.uniform(0.0, 0.05)),
        p_usb_day=float(np.clip(rng.lognormal(np.log(R.FILE_ACTIVE_DAY_FRACTION_MEDIAN), 0.6), 0.02, 0.45)),
        file_per_session=float(max(1.0, rng.normal(R.FILE_EVENTS_PER_ACTIVE_DAY_MEDIAN, 1.0))),
        colleagues=[f"{n}@{INTERNAL}" for n in rng.choice(FIRST, int(rng.integers(10, 20)), replace=False)],
        partners=[f"{n}@{d}" for n, d in zip(rng.choice(FIRST, 6), rng.choice(PARTNER_DOMAINS, 6))][: int(rng.integers(3, 7))],
        sites=list(rng.choice(OTHER_SITES, int(rng.integers(10, 22)), replace=False)),
        cloud=list(rng.choice(CLOUD_SITES, int(rng.integers(1, 3)), replace=False)),
    )


class Simulator:
    def __init__(self, seed: int, days: int = 70, start: str = "2026-09-01", user: str = "USER", pc: str = "SARTHARION",
                 file_profile: str = "cert", attack: str | None = None, attack_day: int | None = None):
        if file_profile not in ("cert", "windows"):
            raise ValueError("file_profile must be 'cert' (CERT path/extension mix) or 'windows' (live Data Agent paths)")
        if attack is not None and attack not in SCENARIOS:
            raise ValueError(f"unknown attack {attack!r}: {sorted(SCENARIOS)}")
        self.seed, self.days, self.user, self.pc, self.profile = seed, days, user.upper(), pc.upper(), file_profile
        self.start = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        self.attack, self.attack_day = attack, attack_day
        self.rng = np.random.default_rng(seed)
        self.h = draw_habits(self.rng)
        self.events: list[Event] = []
        self.truth: list[dict] = []
        self.n = 0
        self.known_files: list[str] = []
        self.addr = f"{self.user.lower()}@{INTERNAL}"
        self.drive = "R:" if file_profile == "cert" else "E:"

    # ------------------------------------------------------------------ helpers
    def _ts(self, day: int, minute: float) -> datetime:
        return (self.start + timedelta(days=day, minutes=float(minute))).replace(microsecond=0)

    def _emit(self, modality, ts, activity, payload, role="normal", scenario="", step=""):
        self.n += 1
        eid = make_event_id("sim", self.seed, self.attack, self.n, modality, ts.isoformat(), activity)
        ev = Event(event_id=eid, modality=modality, host=self.pc, user=self.user, ts_utc=ts, activity=activity,
                   source=f"sim:{self.attack or 'normal'}:{self.seed}", payload={**payload, "_synthetic": True})
        self.events.append(ev)
        self.truth.append({"event_id": eid, "modality": modality, "ts_utc": ts.isoformat(), "activity": activity, "role": role,
                           "scenario": scenario, "step": step})
        return ev

    def _times(self, sessions, n, margin=1.0):
        """n sorted minutes uniformly inside the sessions (total time weighted), at least `margin` minutes from their edges."""
        spans = [(a + margin, b - margin) for a, b in sessions if b - a > 2 * margin]
        if not spans or n <= 0:
            return []
        L = np.array([b - a for a, b in spans]); pick = self.rng.choice(len(spans), n, p=L / L.sum())
        return sorted(float(self.rng.uniform(*spans[i])) for i in pick)

    def _name(self, k=8):
        return "".join(self.rng.choice(list(string.ascii_uppercase + string.digits), k))

    def _ext(self):
        dist = R.FILE_EXT if self.profile == "cert" else R.WINDOWS_EXT
        return str(self.rng.choice(list(dist), p=np.array(list(dist.values())) / sum(dist.values())))

    def _path(self, removable: bool, name=None, ext=None):
        name, ext = name or self._name(), ext or self._ext()
        if self.profile == "cert":           # CERT shapes: R:\x.doc (ROOT) or R:\DIR\x.doc / C:\DIR\x.doc (FOLDER)
            root = self.drive if removable else "C:"
            depth = 1 if (removable and self.rng.random() < R.FILE_PATH_DEPTH[1]) else 2
            return f"{root}\\{name}.{ext}" if depth == 1 else f"{root}\\{self._name(7)}\\{name}.{ext}"
        proj = str(self.rng.choice(PROJECTS))
        if removable:
            return f"{self.drive}\\Backup\\{proj}\\{name}.{ext}"
        return f"C:\\Users\\{self.user}\\Documents\\{proj}\\{name}.{ext}"

    def _file(self, ts, activity, removable_to, removable_from, path=None, role="normal", scenario="", step=""):
        removable = removable_to or removable_from
        path = path or (self.rng.choice(self.known_files) if (self.known_files and self.rng.random() < 0.35 and not removable)
                        else self._path(removable))
        if not removable and path not in self.known_files:
            self.known_files.append(path)
        payload = {"path": str(path), "process": "explorer.exe", "to_removable": bool(removable_to), "from_removable": bool(removable_from)}
        if removable:
            payload["drive"] = self.drive
        return self._emit("file", ts, activity, payload, role, scenario, step)

    def _device(self, ts, activity, role="normal", scenario="", step=""):
        return self._emit("device", ts, activity, {"drive": self.drive, "drive_type": 2, "volume_name": "USB_DRIVE",
                                                   "volume_serial": f"{self.seed:08X}", "removable": True, "interface": "USB"},
                          role, scenario, step)

    def _http(self, ts, activity, domain, role="normal", scenario="", step="", path=None):
        url = f"https://{domain}/{path or self._name(6).lower()}"
        return self._emit("http", ts, activity, {"url": url, "domain": domain, "browser": "chrome"}, role, scenario, step)

    def _email(self, ts, send, to, cc=(), bcc=(), sender=None, attachments=(), size=None, role="normal", scenario="", step=""):
        size = size or int(np.clip(np.exp(self.rng.normal(R.EMAIL_SIZE_LOG1P_MEAN, R.EMAIL_SIZE_LOG1P_STD)), 800, 15e6))
        if attachments:
            size = max(size, 30_000 * len(attachments))
        payload = {"to": ";".join(to), "cc": ";".join(cc), "bcc": ";".join(bcc), "from": sender or self.addr, "size_bytes": int(size),
                   "attachment_names": list(attachments)}
        return self._emit("email", ts, "Email Send" if send else "Email View", payload, role, scenario, step)

    # ------------------------------------------------------------------ normal day
    def _sessions(self, day):
        h, rng = self.h, self.rng
        on = rng.normal(h.logon_center, h.logon_sd)
        off = max(on + 240, rng.normal(h.logoff_center, h.logoff_sd))
        if rng.random() < h.p_break:
            b0 = rng.normal(h.break_center, 15); b1 = b0 + rng.uniform(30, 70)
            if on + 60 < b0 and b1 + 60 < off:
                return [(on, b0), (b1, off)]
        return [(on, off)]

    def _normal_day(self, day, sessions):
        h, rng = self.h, self.rng
        # one Windows session per working day; a break is a lock + unlock (Logon type 7, no Logoff) or, in 26 % of the breaks
        # as in CERT [L], a real Logoff + Logon. The pieces of `sessions` are the periods the employee is at the PC.
        self._emit("logon", self._ts(day, sessions[0][0]), "Logon", {"logon_type": 2})
        for (a0, b0), (a1, b1) in zip(sessions[:-1], sessions[1:]):
            if rng.random() < R.BREAK_WITH_LOGOFF_SHARE:
                self._emit("logon", self._ts(day, b0), "Logoff", {"logon_type": 2})
                self._emit("logon", self._ts(day, a1), "Logon", {"logon_type": 2})
            else:
                self._emit("logon", self._ts(day, a1), "Logon", {"logon_type": 7})
        self._emit("logon", self._ts(day, sessions[-1][1]), "Logoff", {"logon_type": 2})
        # e-mail
        for t in self._times(sessions, int(rng.poisson(h.email_rate))):
            ext = rng.random() < h.p_external
            if rng.random() < 0.05:                                   # occasionally a new correspondent
                (h.partners if ext else h.colleagues).append(f"{self._name(5).lower()}@{rng.choice(PARTNER_DOMAINS) if ext else INTERNAL}")
            pool_ext, pool_int = h.partners, h.colleagues
            atts = [f"{rng.choice(WORDS)}_{self._name(3).lower()}.{rng.choice(['pdf', 'docx', 'xlsx'])}"
                    for _ in range(1 + int(rng.poisson(0.3)))] if rng.random() < R.EMAIL_ATTACHMENT_SHARE else []
            if rng.random() < h.p_send:
                k = 1 + int(rng.poisson(max(0.0, np.expm1(R.EMAIL_RECIPIENTS_LOG1P) - 1)))
                to = list(rng.choice(pool_int, min(k, len(pool_int)), replace=False))
                if ext:
                    to[0] = str(rng.choice(pool_ext))
                bcc = [str(rng.choice(pool_int))] if rng.random() < R.EMAIL_BCC_SHARE else []
                self._email(self._ts(day, t), True, to, bcc=bcc, attachments=atts)
            else:
                sender = str(rng.choice(pool_ext if ext else pool_int))
                cc = list(rng.choice(pool_int, int(rng.integers(0, 3)), replace=False))
                self._email(self._ts(day, t), False, [self.addr], cc=cc, sender=sender, attachments=atts)
        # web
        w = np.linspace(1.0, 0.2, len(h.sites)); w /= w.sum()
        for t in self._times(sessions, int(rng.poisson(h.http_other_rate))):
            dom = str(rng.choice(h.sites, p=w)) if rng.random() > 0.03 else str(rng.choice(OTHER_SITES))
            self._http(self._ts(day, t), "WWW Visit", dom)
        if rng.random() < h.p_cloud_day:
            for t in self._times(sessions, 1 + int(rng.poisson(3))):
                self._http(self._ts(day, t), "WWW Visit", str(rng.choice(h.cloud)))
        if rng.random() < h.p_job_day:
            for t in self._times(sessions, 1 + int(rng.poisson(2))):
                self._http(self._ts(day, t), "WWW Visit", str(rng.choice(JOB_SITES)))
        if rng.random() < h.p_download_day:
            for t in self._times(sessions, 1 + int(rng.poisson(0.5))):
                self._http(self._ts(day, t), "WWW Download", str(rng.choice(h.sites)), path=f"files/{self._name(6).lower()}.pdf")
        if rng.random() < h.p_upload_day:                             # personal backup: a benign look-alike of S5
            for t in self._times(sessions, 1 + int(rng.poisson(0.5))):
                self._http(self._ts(day, t), "WWW Upload", str(rng.choice(h.cloud)))
        # removable media with the files of the session (CERT: file events are removable-media transfers)
        if rng.random() < h.p_usb_day:
            self._usb_session(day, sessions, int(rng.poisson(h.file_per_session)) + 1)

    def _usb_session(self, day, sessions, n_files, role_files="normal", role_dev="normal", scenario="", step="", activity=None,
                     duration=None, at=None):
        rng = self.rng
        dur = duration or float(np.clip(np.exp(rng.normal(R.DEVICE_SESSION_LOG, 0.9)), 2, 120))
        if at is None:
            fits = [(a, b) for a, b in sessions if b - a > dur + 4]
            if not fits:
                return None
            a, b = fits[int(rng.integers(len(fits)))]
            at = float(rng.uniform(a + 1, b - dur - 2))
        self._device(self._ts(day, at), "Connect", role_dev, scenario, step)
        for t in sorted(rng.uniform(at + 0.5, at + dur - 0.5, n_files)):
            if activity is None:
                act = str(rng.choice(list(R.FILE_ACTIVITY), p=np.array(list(R.FILE_ACTIVITY.values())) / sum(R.FILE_ACTIVITY.values())))
                rem = R.FILE_REMOVABLE_BY_ACTIVITY[act]
                to = rng.random() < rem["to_removable_media"]
                frm = (not to) and rng.random() < rem["from_removable_media"] / max(1e-9, 1 - rem["to_removable_media"])
            else:
                act, to, frm = activity
            self._file(self._ts(day, t), act, to, frm, role=role_files, scenario=scenario, step=step)
        self._device(self._ts(day, at + dur), "Disconnect", role_dev, scenario, step)
        return at, at + dur

    # ------------------------------------------------------------------ attacks
    def _attack_days(self):
        A, rng = self.attack_day, self.rng
        if self.attack == "S1_leak":
            d = [A, A + int(rng.integers(2, 5))]
            return d + ([d[-1] + int(rng.integers(1, 3))] if rng.random() < 0.5 else [])
        if self.attack == "S2_jobsearch_theft":
            return list(range(A, A + 28))
        if self.attack == "S3_keylogger":
            return [A, A + 2, A + 3]
        if self.attack == "S4e_email_exfiltration":
            out, d = [], A
            while len(out) < 9:
                out.append(d); d += int(rng.integers(2, 5))
            return out
        if self.attack == "S5_cloud_upload":
            return [A]
        return []

    def _attack(self, day, k, sessions, prev_end):
        """k = index of this day among the attack days. sessions = today's normal sessions (may be empty)."""
        sc, rng, h = self.attack, self.rng, self.h
        if sc == "S1_leak":
            # night session placed relative to THIS employee's own habits (not a universal working-hours rule)
            start = max((sessions[-1][1] if sessions else h.logoff_center) + 180, h.logoff_center + rng.uniform(240, 360))
            end = start + rng.uniform(60, 150)
            self._emit("logon", self._ts(day, start), "Logon", {"logon_type": 2}, "attack_context", sc, "night logon")
            dev = start + rng.uniform(5, 15)
            self._device(self._ts(day, dev), "Connect", "attack_context", sc, "connect")
            t = dev
            for _ in range(int(rng.integers(2, 5))):
                t += rng.uniform(1, 6)
                self._file(self._ts(day, t), "File Open", False, True, path=self._path(True), role="attack_context", scenario=sc,
                           step="read files from USB")
            for _ in range(int(rng.integers(1, 4))):
                t += rng.uniform(1, 8)
                self._http(self._ts(day, t), "WWW Upload", "wikileaks.org", "malicious", sc, "upload to leak site")
            t += rng.uniform(2, 10)
            self._device(self._ts(day, t), "Disconnect", "attack_context", sc, "disconnect")
            self._emit("logon", self._ts(day, max(end, t + 2)), "Logoff", {"logon_type": 2}, "attack_context", sc, "night logoff")
            return
        if not sessions:
            return
        if sc == "S2_jobsearch_theft":
            if rng.random() < 0.8:
                for t in self._times(sessions, 2 + int(rng.poisson(6))):
                    self._http(self._ts(day, t), "WWW Visit", str(rng.choice(JOB_SITES + ["careers.competitor-corp.com"])),
                               "attack_context", sc, "job search")
            if rng.random() < 0.25:
                (t,) = self._times(sessions, 1)
                self._email(self._ts(day, t), True, ["recruiter@competitor-corp.com"], role="attack_context", scenario=sc, step="recruiter")
            if k >= 7 and rng.random() < 0.6:
                self._usb_session(day, sessions, int(rng.integers(2, 7)), "malicious", "attack_context", sc, "copy to USB",
                                  activity=("File Copy", True, False))
            if k >= 14 and rng.random() < 0.15:
                (t,) = self._times(sessions, 1)
                self._http(self._ts(day, t), "WWW Upload", "careers.competitor-corp.com", "malicious", sc, "upload to competitor")
            return
        if sc == "S3_keylogger":
            if k == 0:
                a, b = max(sessions, key=lambda s: s[1] - s[0])
                t = float(rng.uniform(a + 1, a + 0.4 * (b - a)))
                self._http(self._ts(day, t), "WWW Download", "hack-tools-download.net", "malicious", sc, "download keylogger",
                           path="tools/keylogger.exe")
                w = self._usb_session(day, [(t + 2, b)], 0, role_dev="attack_context", scenario=sc, step="connect")
                if w:   # the copy itself, inside that device session
                    self._file(self._ts(day, (w[0] + w[1]) / 2), "File Copy", True, False,
                               path=f"{self.drive}\\keylogger.exe" if self.profile == "cert" else f"{self.drive}\\tools\\keylogger.exe",
                               role="malicious", scenario=sc, step="copy keylogger to USB")
            elif k == 1:
                (t,) = self._times(sessions, 1)
                to = list(rng.choice(h.colleagues, min(len(h.colleagues), 8), replace=False)) + \
                    [f"{n}@{INTERNAL}" for n in rng.choice(FIRST, 12, replace=False)]
                self._email(self._ts(day, t), True, to, role="malicious", scenario=sc, step="mass e-mail")
            else:
                self._usb_session(day, sessions, int(rng.integers(2, 5)), "malicious", "attack_context", sc, "copy logs from USB",
                                  activity=("File Copy", False, True))
            return
        if sc == "S4e_email_exfiltration":
            a, b = sessions[-1]
            t0 = max(a + 1, b - rng.uniform(30, 90))
            ts = sorted(rng.uniform(t0, b - 1, int(rng.integers(3, 7))))
            files = [self._path(False) for _ in ts]
            for t, p in zip(ts, files):
                self._file(self._ts(day, t), "File Open", False, False, path=p, role="attack_context", scenario=sc, step="open documents")
            t = ts[-1]
            for _ in range(int(rng.integers(2, 5))):
                t = min(b - 0.2, t + rng.uniform(0.3, 3))
                atts = [p.split("\\")[-1] for p in rng.choice(files, int(rng.integers(1, 4)))]
                self._email(self._ts(day, t), True, [f"{self.user.lower()}.private@personal-mail.com"], attachments=atts,
                            size=int(rng.uniform(4e5, 4e6)), role="malicious", scenario=sc, step="e-mail documents to personal address")
            return
        if sc == "S5_cloud_upload":
            (t,) = self._times(sessions, 1, margin=15)
            for _ in range(int(rng.integers(3, 6))):
                t += rng.uniform(0.1, 2)
                self._http(self._ts(day, t), "WWW Upload", "dropbox.com", "malicious", sc, "upload to cloud storage")
            return

    # ------------------------------------------------------------------ run
    def run(self):
        att_days = self._attack_days() if self.attack else []
        if att_days and (self.attack_day is None or att_days[-1] >= self.days - 3):
            raise ValueError(f"attack {self.attack} needs days {att_days[0]}..{att_days[-1]} inside the {self.days}-day timeline")
        # steps of S3/S4e/S5 need a working session: a step planned on a day off is postponed to the next working day;
        # S2 is a 28-day period (nothing to do on days off); S1 opens its own night session
        pending, executed = list(enumerate(att_days)), []
        for day in range(self.days):
            date = self.start + timedelta(days=day)
            weekday = date.weekday() < 5
            works = (weekday and self.rng.random() > self.h.p_absent) or (not weekday and self.rng.random() < self.h.p_weekend)
            sessions = self._sessions(day) if works else []
            if sessions:
                self._normal_day(day, sessions)
            while pending and pending[0][1] <= day:
                if self.attack == "S2_jobsearch_theft" and pending[0][1] < day:
                    pending.pop(0); continue
                if not sessions and self.attack != "S1_leak":
                    break
                k, _ = pending.pop(0)
                self._attack(day, k, sessions, None)
                executed.append(day)
                if self.attack != "S2_jobsearch_theft":
                    break                                           # one step per day
        att_days = sorted(set(executed))
        order = np.argsort([e.ts_utc for e in self.events], kind="stable")
        self.events = [self.events[i] for i in order]
        truth = pd.DataFrame(self.truth).set_index("event_id").loc[[e.event_id for e in self.events]].reset_index()
        meta = {"seed": self.seed, "user": self.user, "pc": self.pc, "days": self.days, "start": self.start.date().isoformat(),
                "file_profile": self.profile, "attack": self.attack, "attack_day": self.attack_day,
                "attack_days": att_days, "attack_description": SCENARIOS.get(self.attack), "habits": asdict(self.h),
                "n_events": len(self.events), "reference": "behavior_agent/simulate/reference.py"}
        return self.events, truth, meta
