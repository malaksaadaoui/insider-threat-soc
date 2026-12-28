"""Usual habits and missing data, without statistics in any decision: the code COUNTS facts.

  usual_habits()     what is usual for each employee, described from their clean days (readable profile, Habits tab)
  data_status()      which sources are collected, missing or silent for each employee (missing data is not behaviour;
                     the incident investigator is told about it)

There are no daily or weekly LLM reports any more (December 2026): the risk engine (behavior_agent/risk/) works all day and the
Behavior Agent investigates incidents (behavior_agent/investigate.py).

    python -m behavior_agent.evolution            # habits + data status"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from behavior_agent import artifacts

log = logging.getLogger("behavior_agent.evolution")
ROOT = artifacts.ROOT
SRC = {"authentication": "logon", "email": "email", "device": "USB device", "file": "file", "http": "web"}
QUARANTINE_DAYS = 14             # the habits are described from clean days older than this (as the personal cards)
WEEK_COUNTS = ["logons", "emails_sent", "emails_viewed", "emails_with_external_recipient", "emails_with_attachment",
               "emails_with_bcc", "emails_to_a_new_recipient", "usb_connections", "file_events", "files_copied_to_usb",
               "files_opened_from_usb", "web_requests", "web_new_domains", "web_uploads", "job_site_requests",
               "cloud_storage_requests", "leak_or_hacking_site_requests", "webmail_requests", "logons_on_a_new_pc"]

def _hm(x) -> float | None:
    if not isinstance(x, str) or ":" not in x:
        return None
    h, m = x.split(":")[:2]
    return int(h) * 60 + int(m)


def _fmt_hm(v: float | None) -> str | None:
    return None if v is None or v != v else f"{int(v) // 60:02d}:{int(v) % 60:02d}"


# ---------------------------------------------------------------------------------------------------------- facts by code
def _day_facts(mods: dict, url: dict) -> pd.DataFrame:
    """One row per (user, day) with simple counts of what happened (observed facts only)."""
    rows = []
    def add(f, m, cols):
        if f is None or not len(f):
            return
        x = f.assign(day=pd.to_datetime(f["timestamp"]).dt.strftime("%Y-%m-%d"), hm=pd.to_datetime(f["timestamp"]).dt.strftime("%H:%M"))
        for (u, d), g in x.groupby(["user", "day"]):
            r = {"user": u, "day": d, f"{m}_first": g["hm"].min(), f"{m}_last": g["hm"].max()}
            r.update({k: fn(g) for k, fn in cols.items()})
            rows.append(r)
    b = lambda c: (lambda g: int(g[c].astype(float).gt(0).sum()) if c in g else 0)
    add(mods.get("authentication"), "logon", {"logons": lambda g: int((g["activity"] == "Logon").sum()),
                                             "logoffs": lambda g: int((g["activity"] == "Logoff").sum()),
                                             "logons_at_unusual_time_for_this_employee": b("is_unusual_time"),
                                             "logons_on_a_new_pc": b("is_new_user_pc_pair")})
    add(mods.get("email"), "email", {"emails_sent": b("is_send"), "emails_viewed": lambda g: int((g["is_send"].astype(float) == 0).sum()),
                                     "emails_with_external_recipient": b("has_external"), "emails_with_attachment": b("has_attachment"),
                                     "emails_with_bcc": b("has_bcc"), "emails_to_a_new_recipient": b("has_novel_recipient")})
    add(mods.get("device"), "usb", {"usb_connections": lambda g: int((g["activity"] == "Connect").sum())})
    add(mods.get("file"), "file", {"file_events": lambda g: int(len(g)), "files_copied_to_usb": b("to_removable_media"),
                                   "files_opened_from_usb": b("from_removable_media"), "distinct_files": lambda g: int(g["filename"].nunique())})
    def web(g):
        ids = [str(i) for s in g["source_ids"] for i in (s or [])]
        doms = sorted({str(url.get(i, "")).split("/")[2] if "//" in str(url.get(i, "")) else str(url.get(i, "")) for i in ids} - {""})
        cats = {}
        for c in ("cat_job_search", "cat_cloud_storage", "cat_leak_hacktivism", "cat_hacking_security", "cat_webmail"):
            if c in g:
                k = int((g[c].astype(float) > 0).sum())
                if k:
                    cats[c[4:].replace("_", " ")] = k
        up = g[g["act_upload"].astype(float) > 0] if "act_upload" in g else g.iloc[:0]
        upd = sorted({str(url.get(str(i), "")).split("/")[2] for s in up["source_ids"] for i in (s or []) if "//" in str(url.get(str(i), ""))})
        n = g["n_requests"].astype(float)
        req = lambda c: int(round(float((n * g[c].astype(float)).sum()))) if c in g else 0
        return {"web_upload_sites": upd[:6],
                "web_requests": int(n.sum()), "web_new_domains": int(g["n_new_domains"].astype(float).sum()),
                "web_uploads": req("act_upload"),
                "job_site_requests": req("cat_job_search"), "cloud_storage_requests": req("cat_cloud_storage"),
                "leak_or_hacking_site_requests": req("cat_leak_hacktivism") + req("cat_hacking_security"),
                "webmail_requests": req("cat_webmail"),
                "web_hours_by_category": cats, "web_domains": doms[:12]}
    f = mods.get("http")
    if f is not None and len(f):
        x = f.assign(day=pd.to_datetime(f["timestamp"]).dt.strftime("%Y-%m-%d"), hm=pd.to_datetime(f["timestamp"]).dt.strftime("%H:%M"))
        for (u, d), g in x.groupby(["user", "day"]):
            rows.append({"user": u, "day": d, "web_first": g["hm"].min(), "web_last": g["hm"].max(), **web(g)})
    if not rows:
        return pd.DataFrame(columns=["user", "day"])
    df = pd.DataFrame(rows)
    agg = {c: "first" for c in df.columns if c not in ("user", "day")}
    return df.groupby(["user", "day"], as_index=False).agg(agg)


def day_facts(built: dict, csv_dir: Path) -> pd.DataFrame:
    url = {}
    hv = csv_dir / "http.csv"
    if hv.exists():
        h = pd.read_csv(hv, dtype=str, keep_default_na=False, usecols=["id", "url"]); url = dict(zip(h["id"], h["url"]))
    f = _day_facts(built["modules"], url)
    for c in WEEK_COUNTS:
        if c not in f:
            f[c] = 0
    f[WEEK_COUNTS] = f[WEEK_COUNTS].apply(pd.to_numeric, errors="coerce").fillna(0)
    firsts = [c for c in f.columns if c.endswith("_first")]; lasts = [c for c in f.columns if c.endswith("_last")]
    f["start_min"] = f[firsts].apply(lambda r: min([v for v in map(_hm, r) if v is not None], default=np.nan), axis=1)
    f["end_min"] = f[lasts].apply(lambda r: max([v for v in map(_hm, r) if v is not None], default=np.nan), axis=1)
    return f


# ---------------------------------------------------------------------------------------------------------- L2 habits
def usual_habits(facts: pd.DataFrame, personal: pd.DataFrame, built: dict, through: str) -> dict:
    """{user: readable profile} from the employee's clean days older than QUARANTINE_DAYS (descriptive only)."""
    clean = personal.groupby(["user", "day"])["clean_day"].first().astype(str).str.lower().eq("true")
    limit = (pd.Timestamp(through) - pd.Timedelta(days=QUARANTINE_DAYS)).strftime("%Y-%m-%d")
    pcs = {}
    for m, fr in built["modules"].items():
        if fr is None or not len(fr) or "pc" not in fr:
            continue
        x = fr.assign(day=pd.to_datetime(fr["timestamp"]).dt.strftime("%Y-%m-%d"))[["user", "day", "pc"]]
        pcs[m] = x
    pcd = pd.concat(pcs.values()).drop_duplicates() if pcs else pd.DataFrame(columns=["user", "day", "pc"])
    pcd = pcd[pcd["pc"].fillna("").astype(str).str.strip() != ""]
    out = {}
    for u, g in facts.groupby("user"):
        days = [d for d in g["day"] if clean.get((u, d), False) and d <= limit]
        x = g[g["day"].isin(days)]
        if not len(x):
            out[u] = {"clean_days_described": 0, "note": "not enough clean history yet (only clean days older than "
                                                         f"{QUARANTINE_DAYS} days are used): nothing is usual yet"}
            continue
        typ = {}
        for c in WEEK_COUNTS:
            v = x[c].astype(float)
            if v.max() > 0:
                typ[c] = {"typical_per_active_day": round(float(v.median()), 1), "most_in_one_clean_day": int(v.max())}
        p = pcd[(pcd["user"] == u) & (pcd["day"].isin(days))]
        pc_share = (p.groupby("pc")["day"].nunique() / max(1, len(days))).sort_values(ascending=False)
        doms = {}
        for lst in x.get("web_domains", pd.Series(dtype=object)):
            for dmn in (lst if isinstance(lst, list) else []):
                doms[dmn] = doms.get(dmn, 0) + 1
        out[u] = {"clean_days_described": int(len(x)), "from": min(days), "to": max(days),
                  "usual_start_of_activity": _fmt_hm(float(x["start_min"].median())) if x["start_min"].notna().any() else None,
                  "usual_end_of_activity": _fmt_hm(float(x["end_min"].median())) if x["end_min"].notna().any() else None,
                  "earliest_start_seen": _fmt_hm(float(x["start_min"].min())) if x["start_min"].notna().any() else None,
                  "latest_end_seen": _fmt_hm(float(x["end_min"].max())) if x["end_min"].notna().any() else None,
                  "computers_used": [{"pc": k, "share_of_days": round(float(v), 2)} for k, v in pc_share.head(4).items()],
                  "websites_visited_most_days": [k for k, _ in sorted(doms.items(), key=lambda t: -t[1])[:8]],
                  "activity_on_a_usual_day": typ}
    return out


# ---------------------------------------------------------------------------------------------------------- data status
def _longest_gap(days: list[str], until: str) -> tuple[int, int]:
    """(longest gap in days between two consecutive active days before the last one, current gap from the last one to until)."""
    ds = sorted(pd.Timestamp(d) for d in days)
    gaps = [(b - a).days for a, b in zip(ds, ds[1:])]
    return (max(gaps) if gaps else 0), (pd.Timestamp(until) - ds[-1]).days


def data_status(built: dict, users: list[str], through: str) -> dict:
    """{user: {"sources": {source: {...}}, "missing": [...], "silent": [...]}} - missing data is never behaviour.
    A source is "silent" when it has been quiet for longer than ANY earlier quiet period of the same employee (a counted
    fact of their own past, no fixed number of days): people do not use a USB key every day, and that is not a problem."""
    days = {}
    for m, fr in built["modules"].items():
        if m not in SRC or fr is None or not len(fr):
            continue
        d = fr.assign(day=pd.to_datetime(fr["timestamp"]).dt.strftime("%Y-%m-%d")).groupby("user")["day"].unique()
        for u, v in d.items():
            days[(u, m)] = sorted(v)
    out = {}
    for u in users:
        all_days = sorted({d for m in SRC for d in days.get((u, m), [])})
        any_last = all_days[-1] if all_days else None
        src, missing, silent = {}, [], []
        for m, name in SRC.items():
            if (u, m) not in days:
                src[name] = {"status": "not collected"}; missing.append(name); continue
            longest, now_gap = _longest_gap(days[(u, m)], any_last)
            st = "silent" if now_gap > longest and now_gap > 0 and len(days[(u, m)]) > 1 else "collected"
            src[name] = {"status": st, "first_day": days[(u, m)][0], "last_day": days[(u, m)][-1], "active_days": len(days[(u, m)]),
                         "longest_quiet_period_before_days": longest, "quiet_now_days": now_gap}
            if st == "silent":
                silent.append(name)
        longest_all, idle = _longest_gap(all_days, through) if all_days else (0, None)
        out[u] = {"sources": src, "missing": missing, "silent": silent, "last_activity_day": any_last,
                  "days_without_any_activity": idle, "longest_break_before_days": longest_all,
                  "no_activity_longer_than_ever": bool(idle is not None and idle > longest_all and len(all_days) > 1),
                  "note": "missing or silent sources are a collection problem, not behaviour"}
    return out


# ---------------------------------------------------------------------------------------------------------- L3 timeline

def update(dataset: str, personal: pd.DataFrame, built: dict, through: str, *_ignored, **__ignored) -> dict:
    """Compute and save the usual habits and the data status of every employee."""
    csv_dir = ROOT / "data" / "pipeline" / dataset
    facts = day_facts(built, csv_dir)
    users = sorted(personal["user"].unique())
    habits = usual_habits(facts, personal, built, through)
    status = data_status(built, users, through)
    for name, obj in (("usual_habits.json", habits), ("data_status.json", status)):
        (csv_dir / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return {"employees": len(users), "missing_data": sorted(u for u in users if (status.get(u) or {}).get("missing"))}


def load_all(dataset: str) -> dict:
    d = ROOT / "data" / "pipeline" / dataset
    j = lambda n: json.loads((d / n).read_text(encoding="utf-8")) if (d / n).exists() else {}
    return {"habits": j("usual_habits.json"), "status": j("data_status.json")}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="unified")
    a = ap.parse_args()
    from behavior_agent.preprocess import fusion
    csv_dir = ROOT / "data" / "pipeline" / a.dataset
    personal = pd.read_csv(csv_dir / "personal_scores.csv", dtype={"event_id": str})
    through = json.loads((ROOT / "reports" / a.dataset / "_ranking.json").read_text(encoding="utf-8"))["through_day"]
    built = fusion.build_all(csv_dir, path_adapter="path_adapter_v1")
    print(json.dumps(update(a.dataset, personal, built, through), indent=1))


if __name__ == "__main__":
    main()
