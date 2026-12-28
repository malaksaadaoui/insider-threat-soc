"""Raw events -> CERT-format CSVs, so the existing preprocessing runs unchanged.

  logon.csv   id,date,user,pc,activity                                         (Logon / Logoff)
  device.csv  id,date,user,pc,file_tree,activity                               (Connect / Disconnect)
  file.csv    id,date,user,pc,filename,activity,to_removable_media,from_removable_media,content

`date` is local wall-clock time as %m/%d/%Y %H:%M:%S (CERT format). Hour-of-day features depend on it, so give the time zone of the PCs: --tz.
Usage:  python -m data_agent.export.to_cert_csv --db data/raw_events.db --out data/cert --tz Africa/Tunis

ML Model Filtering:
  File events are filtered to include only activities present in the training vocabulary:
    file_copy, file_delete, file_open, file_write
  Unsupported activities are excluded from file.csv but preserved in raw_events.db and file_unsupported.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

DATE_FMT = "%m/%d/%Y %H:%M:%S"
COPY_PROCESSES = {"explorer.exe", "robocopy.exe", "xcopy.exe", "cmd.exe", "powershell.exe", "pwsh.exe"}


def load_raw(db: str | Path, since: str | None = None, until: str | None = None) -> pd.DataFrame:
    q, args = "SELECT event_id, modality, host, user, ts_utc, activity, source, payload FROM raw_events WHERE 1=1", []
    if since:
        q += " AND ts_utc >= ?"; args.append(pd.Timestamp(since, tz="UTC").isoformat())
    if until:
        q += " AND ts_utc < ?"; args.append(pd.Timestamp(until, tz="UTC").isoformat())
    with sqlite3.connect(str(db)) as con:
        df = pd.read_sql_query(q + " ORDER BY ts_utc, event_id", con, params=args)
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, format="ISO8601")
    return df


def is_synthetic(df: pd.DataFrame) -> pd.Series:
    """Events written by the LLM scenario generator (agent/): source 'llm_agent:*' or payload flag `_synthetic`."""
    flag = df["payload"].map(lambda p: bool(json.loads(p).get("_synthetic", False)) if p else False)
    return df["source"].astype(str).str.startswith("llm_agent:") | flag


def synthetic_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Ground truth of the synthetic events, kept OUT of the CSVs the model reads (evaluation only)."""
    pay = df["payload"].map(json.loads)
    return pd.DataFrame({"id": df["event_id"].to_numpy(), "modality": df["modality"].to_numpy(), "user": df["user"].to_numpy(),
                         "ts_utc": df["ts_utc"].astype(str).to_numpy(), "label": pay.map(lambda p: p.get("_label", "")).to_numpy(),
                         "scenario": pay.map(lambda p: p.get("_scenario", "")).to_numpy(),
                         "scenario_id": pay.map(lambda p: p.get("_scenario_id", "")).to_numpy(),
                         "objective": pay.map(lambda p: p.get("_objective", "")).to_numpy()})


SYNTH_USER, SYNTH_PC = "SYNTH01", "PC-SYNTH01"      # = agentic_config identity (data_agent/synthetic/identity.py)


def assign_synthetic_identity(df: pd.DataFrame, syn: pd.Series, user: str = SYNTH_USER, pc: str = SYNTH_PC) -> pd.DataFrame:
    """Unified dataset: generated events that use a real identity get their OWN employee identity, so they never enter a real employee's
    timeline (CERT layout: many employees in one file, each with a coherent history). The generator's employee name is
    also replaced inside the payload where it denotes the same person: profile paths (\\Users\\<name>\\) and the
    local part of e-mail addresses (<name>@...). Domains are kept (the e-mail features only use the domain)."""
    if not syn.any():
        return df
    df = df.copy()
    # only generated events whose employee or PC is ALSO a real one are moved; a generator that already uses its own
    # identities (e.g. the simulated population EMP001@PC-EMP001) keeps them
    real_users = set(df.loc[~syn, "user"].astype(str).str.upper())
    real_hosts = set(df.loc[~syn, "host"].astype(str).str.upper())
    clash = syn & (df["user"].astype(str).str.upper().isin(real_users | real_hosts) |
                   df["host"].astype(str).str.upper().isin(real_hosts))
    if not clash.any():
        return df
    syn = clash
    olds = sorted({str(u) for u in df.loc[syn, "user"] if str(u)}, key=len, reverse=True)
    df.loc[syn, "user"] = user
    df.loc[syn, "host"] = pc
    if not olds:
        return df
    alt = "|".join(map(re.escape, olds))
    rx_path = re.compile(r"(\\Users\\)(?:" + alt + r")(?=\\|$)", re.I)
    rx_mail = re.compile(r"(?<![\w.+-])(?:" + alt + r")@", re.I)

    def fix(v):
        if isinstance(v, str):
            return rx_mail.sub(user.lower() + "@", rx_path.sub(lambda m: m.group(1) + user, v))
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, dict):
            return {k: (fix(x) if not k.startswith("_") else x) for k, x in v.items()}
        return v
    df.loc[syn, "payload"] = df.loc[syn, "payload"].map(lambda p: json.dumps(fix(json.loads(p))) if p else p)
    return df


def fix_http_identity(df: pd.DataFrame) -> pd.DataFrame:
    """Older HTTP agent versions stored the PC name as the user (user == host). The browser history it read belongs to the
    account running the agents; that same account is recorded by the real file agent on the same host. The user is
    corrected only when exactly ONE such account exists for the host; otherwise the rows are left as they are (logged)."""
    http_bad = (df["modality"] == "http") & (df["user"].str.upper() == df["host"].str.upper())
    if not http_bad.any():
        return df
    df = df.copy()
    agent_src = df["source"].astype(str).str.match(r"^(watchdog|win:)")
    for host in df.loc[http_bad, "host"].unique():
        accts = sorted(set(df.loc[agent_src & (df["host"] == host) & (df["modality"] == "file"), "user"]) - {host})
        rows = http_bad & (df["host"] == host)
        if len(accts) == 1:
            df.loc[rows, "user"] = accts[0]
            log.info("HTTP identity: %d rows on %s re-attributed from the PC name to %s", int(rows.sum()), host, accts[0])
        else:
            log.warning("HTTP identity: %d rows on %s keep user=%s (agent accounts found: %s)", int(rows.sum()), host, host, accts)
    return df


def _addr_list(v) -> str:
    """CERT r6.2 address fields are ';'-separated."""
    items = v if isinstance(v, (list, tuple)) else re.split(r"[;,\s]+", str(v or ""))
    return ";".join(str(x).strip() for x in items if str(x).strip())


def local_date(ts_utc: pd.Series, tz: str) -> pd.Series:
    return ts_utc.dt.tz_convert(tz).dt.strftime(DATE_FMT)


def base(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    return pd.DataFrame({"id": df["event_id"], "date": local_date(df["ts_utc"], tz), "user": df["user"], "pc": df["host"]})


def default_labels_path(out_dir: str | Path) -> Path:
    """Unified dataset: labels live OUTSIDE the CSV folder the model reads."""
    out = Path(out_dir)
    return out.parent / "labels" / f"{out.name}_labels.csv"


def export(db: str | Path, out_dir: str | Path, tz: str = "UTC", since: str | None = None, until: str | None = None,
           infer_copy: bool = True, dataset: str = "all", labels_out: str | Path | None = None,
           synthetic_user: str = SYNTH_USER, synthetic_pc: str = SYNTH_PC) -> dict[str, int]:
    """dataset:
      'unified'   one shared dataset: Data Agent collectors + LLM generator in the same CSVs (one model input). Generated
                  events carry their own employee identity (synthetic_user / synthetic_pc, see assign_synthetic_identity);
                  their labels go to labels_out (default <out>/../labels/<out name>_labels.csv), never into the CSV folder.
      'real'      Data Agent collectors only.
      'synthetic' LLM generator only; labels -> labels.csv next to the CSVs, never inside them.
      'all'       legacy behaviour: everything mixed as recorded, no labels, no identity change."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = load_raw(db, since, until)
    if dataset != "all":
        syn = is_synthetic(df)
        if dataset == "synthetic":
            df = df[syn].reset_index(drop=True)
            synthetic_labels(df).to_csv(out / "labels.csv", index=False)
        elif dataset == "real":
            df = df[~syn].reset_index(drop=True)
        elif dataset == "unified":
            df = fix_http_identity(df)                         # real-agent rule only (synthetic sources are not counted)
            df = assign_synthetic_identity(df, syn, synthetic_user, synthetic_pc)
            lab = Path(labels_out) if labels_out else default_labels_path(out)
            if lab.resolve().parent == out.resolve():
                raise ValueError("labels_out must be outside the CSV folder read by the model")
            lab.parent.mkdir(parents=True, exist_ok=True)
            synthetic_labels(df[syn].reset_index(drop=True)).to_csv(lab, index=False)
            (out / "labels.csv").unlink(missing_ok=True)        # stale file of a 'synthetic' export into the same folder
        else:
            raise ValueError(f"dataset must be unified, real, synthetic or all, not {dataset!r}")
    df = fix_http_identity(df)
    sizes = {}

    lg = df[df.modality == "logon"]
    lo = base(lg, tz); lo["activity"] = lg["activity"].to_numpy()
    lo.to_csv(out / "logon.csv", index=False); sizes["logon"] = len(lo)

    fl = df[df.modality == "file"].reset_index(drop=True)
    pay_file = fl["payload"].map(json.loads)

    fi = base(fl, tz)
    fi["filename"] = pay_file.map(lambda p: p.get("path", "")).to_numpy()
    act = fl["activity"].to_numpy().copy()

    # Map Watchdog activities → CERT vocabulary.
    # "File Create" and "File Write" both map to "file_write";
    # the infer_copy step below promotes to "file_copy" when to_removable=True.
    activity_map = {
        "File Create": "file_write",   # new file = write
        "File Write":  "file_write",
        "File Delete": "file_delete",
        "File Open":   "file_open",
        "File Copy":   "file_copy",
        # File Move / Rename: same-drive moves are suppressed by the agent and never
        # reach the CSV. Cross-drive moves arrive as file_copy. This entry is a
        # safety fallback only.
        "File Move":   "file_write",
    }
    act = pd.Series(act).map(
        lambda a: activity_map.get(a, a.lower().replace(" ", "_"))
    ).to_numpy()

    if infer_copy:
        # Watchdog process is always "watchdog" (never in COPY_PROCESSES),
        # so use to_removable=True as the copy signal instead.
        is_copy = (
            pd.Series(act).isin(["file_write"]) &
            pay_file.map(lambda p: bool(p.get("to_removable")))
        ).to_numpy()
        act[is_copy] = "file_copy"

    fi["activity"] = act
    fi["to_removable_media"] = pay_file.map(lambda p: "True" if p.get("to_removable") else "False").to_numpy()
    fi["from_removable_media"] = pay_file.map(lambda p: "True" if p.get("from_removable") else "False").to_numpy()
    fi["content"] = ""
    
    # Filter for ML model: only include activities present in training data vocabulary
    # Training vocab (from preprocessing_config.json): file_copy, file_delete, file_open, file_write
    SUPPORTED_ACTIVITIES = {"file_copy", "file_delete", "file_open", "file_write"}
    supported_mask = pd.Series(act).isin(SUPPORTED_ACTIVITIES).to_numpy()
    fi_supported = fi[supported_mask].reset_index(drop=True)
    fi_unsupported = fi[~supported_mask].reset_index(drop=True)
    
    fi_supported.to_csv(out / "file.csv", index=False)
    sizes["file"] = len(fi_supported)
    
    # Save unsupported events to separate file for inspection (silent)
    if len(fi_unsupported) > 0:
        fi_unsupported.to_csv(out / "file_unsupported.csv", index=False)
    else:
        # Remove stale unsupported file if exists
        (out / "file_unsupported.csv").unlink(missing_ok=True)

    # device.csv file_tree (CERT convention): a Connect row lists the device's content, a Disconnect row is EMPTY.
    # Connect, in order of preference:
    #   1. the snapshot the device collector took when the drive was plugged in (payload "file_tree": root + folders);
    #   2. otherwise (older collector versions, simulated / LLM events) the folders of the file events of that device
    #      session (Connect -> next Disconnect on the same PC and drive);
    #   3. otherwise the drive root alone: a connected drive always has at least its root.
    dv = df[df.modality == "device"].reset_index(drop=True)
    pay_device = dv["payload"].map(json.loads)
    de = base(dv, tz)
    session_trees = [""] * len(dv)

    if len(dv) and len(fl):
        # Build session windows: list of (drive, connect_ts, disconnect_ts)
        sessions = []
        connect_by_drive: dict = {}
        for _, row in dv.sort_values("ts_utc").iterrows():
            p = json.loads(row["payload"])
            drive = (row["host"], p.get("drive", ""))           # a session belongs to one PC (several PCs in one dataset)
            act_dv = row["activity"]
            if act_dv == "Connect":
                connect_by_drive[drive] = row["ts_utc"]
            elif act_dv == "Disconnect" and drive in connect_by_drive:
                sessions.append((drive, connect_by_drive.pop(drive), row["ts_utc"]))
        # Drives still connected at end of window (no Disconnect seen)
        for drive, connect_ts in connect_by_drive.items():
            sessions.append((drive, connect_ts, df["ts_utc"].max()))

        # For each device event, find its session window and collect file dirs
        file_ts    = fl["ts_utc"].to_numpy()
        file_host  = fl["host"].to_numpy()
        file_drive = pay_file.map(lambda p: p.get("drive", "")).to_numpy()
        file_path  = pay_file.map(lambda p: p.get("path", "")).to_numpy()

        def session_file_tree(row_ts, drive):
            # Find the session window this device row belongs to
            for s_drive, s_start, s_end in sessions:
                if s_drive != drive:
                    continue
                if s_start <= row_ts <= s_end:
                    mask = (file_host == drive[0]) & (file_drive == drive[1]) & (file_ts >= s_start) & (file_ts <= s_end)
                    dirs = set()
                    for fp in file_path[mask]:
                        d = "\\".join(fp.replace("/", "\\").split("\\")[:-1])
                        if d:
                            dirs.add(d)
                    return ";".join(sorted(dirs))
            return ""

        session_trees = [
            session_file_tree(row_ts, (dv["host"].iloc[i], pay_device.iloc[i].get("drive", "")))
            for i, row_ts in enumerate(dv["ts_utc"])
        ]

    def connect_tree(p: dict, session_tree: str) -> str:
        snap = p.get("file_tree")
        if isinstance(snap, (list, tuple)):
            snap = ";".join(str(x) for x in snap if str(x).strip())
        if isinstance(snap, str) and snap.strip():
            return snap
        if session_tree:
            return session_tree
        drive = str(p.get("drive", "")).strip().rstrip("\\/")
        return f"{drive}\\" if drive else ""

    de["activity"] = dv["activity"].to_numpy()
    de["file_tree"] = [connect_tree(pay_device.iloc[i], session_trees[i]) if a == "Connect" else ""
                       for i, a in enumerate(de["activity"])]
    de = de[["id", "date", "user", "pc", "file_tree", "activity"]]
    de.to_csv(out / "device.csv", index=False); sizes["device"] = len(de)
    
    # HTTP: WWW Visit / WWW Download
    ht = df[df.modality == "http"].reset_index(drop=True)
    if len(ht):
        pay_http = ht["payload"].map(json.loads)
        hm = base(ht, tz)
        hm["url"] = pay_http.map(lambda p: p.get("url", "")).to_numpy()
        hm["domain"] = pay_http.map(lambda p: p.get("domain", "")).to_numpy()
        hm["activity"] = ht["activity"].to_numpy()
        hm.to_csv(out / "http.csv", index=False); sizes["http"] = len(hm)
    
    # Email -> CERT r6.2 layout: id,date,user,pc,to,cc,bcc,from,activity,size,attachments,content
    # (activity Send / View; addresses ';'-separated; attachments = file names ';'-separated, or a count when only the count is known)
    em = df[df.modality == "email"].reset_index(drop=True)
    if len(em):
        pay_email = em["payload"].map(json.loads)
        email_df = base(em, tz)
        email_df["to"] = pay_email.map(lambda p: _addr_list(p.get("to", ""))).to_numpy()
        email_df["cc"] = pay_email.map(lambda p: _addr_list(p.get("cc", ""))).to_numpy()
        email_df["bcc"] = pay_email.map(lambda p: _addr_list(p.get("bcc", ""))).to_numpy()
        email_df["from"] = pay_email.map(lambda p: _addr_list(p.get("from", ""))).to_numpy()
        email_act = {"Email Send": "Send", "Email Receive": "View", "Email View": "View", "Send": "Send", "View": "View"}
        email_df["activity"] = em["activity"].map(lambda a: email_act.get(a, a)).to_numpy()
        email_df["size"] = pay_email.map(lambda p: int(p.get("size_bytes", p.get("size", 0)) or 0)).to_numpy()
        def attachments(p):
            names = [n for n in (p.get("attachment_names") or []) if str(n).strip()]
            if names:
                return ";".join(names)
            n = int(p.get("attachment_count", 0) or 0) or (1 if p.get("has_attachment") else 0)
            return str(n) if n else ""
        email_df["attachments"] = pay_email.map(attachments).to_numpy()
        email_df["content"] = ""
        email_df.to_csv(out / "email.csv", index=False); sizes["email"] = len(email_df)

    return sizes


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/raw_events.db"); ap.add_argument("--out", default="data/cert")
    ap.add_argument("--tz", default="UTC", help="IANA time zone of the PCs, e.g. Africa/Tunis")
    ap.add_argument("--since"); ap.add_argument("--until")
    ap.add_argument("--no-infer-copy", action="store_true")
    ap.add_argument("--dataset", default="all", choices=["unified", "real", "synthetic", "all"])
    ap.add_argument("--labels-out", help="unified: labels file (default <out>/../labels/<out name>_labels.csv)")
    ap.add_argument("--synthetic-user", default=SYNTH_USER); ap.add_argument("--synthetic-pc", default=SYNTH_PC)
    a = ap.parse_args()
    result = export(a.db, a.out, a.tz, a.since, a.until, not a.no_infer_copy, a.dataset, a.labels_out,
                    a.synthetic_user, a.synthetic_pc)
    print(f"Export complete: {result}")
