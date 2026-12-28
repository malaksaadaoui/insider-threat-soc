"""HTTP (http.csv) -> tokens, ported from `http-events-causal-pipeline-http-events-causal.ipynb` cells 1-2 (domain from the URL,
domain category, causal is_new_domain_for_user) and the fusion notebook's load_http_events (cell 7): one token per
(user, calendar day, domain category, request type). No fitted parameter is involved.

A token aggregates a whole day, so it is final only once the day is over (the scoring service waits for the day to close)."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

JOB_SEARCH_DOMAINS = {"indeed.com", "linkedin.com", "glassdoor.com", "monster.com",
                      "ziprecruiter.com", "careerbuilder.com", "simplyhired.com", "dice.com"}
CLOUD_STORAGE_DOMAINS = {"dropbox.com", "drive.google.com", "docs.google.com", "onedrive.live.com",
                         "box.com", "icloud.com", "mega.nz", "wetransfer.com"}
TRAINED_ACTS = ["WWW Download", "WWW Upload", "WWW Visit"]
HTTP_CATS = ["leak_hacktivism", "hacking_security", "cloud_storage", "job_search", "webmail", "social", "other"]


def categorize_domain(dom: str) -> str:
    if not dom:
        return "unknown"
    if dom in JOB_SEARCH_DOMAINS or any(k in dom for k in ("job", "career", "hire", "resume", "cv")):
        return "job_search"
    if dom in CLOUD_STORAGE_DOMAINS or any(k in dom for k in ("cloud", "drive", "storage", "dropbox", "box", "transfer")):
        return "cloud_storage"
    return "other"


def visits(csv_path) -> pd.DataFrame:
    """Cells 1-2: one row per request with domain, domain_category, is_new_domain_for_user (all months in order)."""
    path = str(csv_path).replace("\\", "/")
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    act_expr = "TRIM(activity)" if "activity" in header else "'WWW Visit'"
    con = duckdb.connect()
    m_df = con.execute(f"""
        SELECT
            TRIM(id) AS id,
            strptime(date, '%m/%d/%Y %H:%M:%S') AS date,
            TRIM(user) AS user,
            TRIM(pc) AS pc,
            url,
            NULLIF(
                LOWER(REGEXP_REPLACE(REGEXP_EXTRACT(url, '(?i)^https?://([^/?#]+)', 1), '^www\\.', '')),
                ''
            ) AS domain,
            {act_expr} AS activity,
            substr(date, 7, 4) || '-' || substr(date, 1, 2) AS ym
        FROM read_csv('{path}', all_varchar=true, header=true, delim=',', quote='"', escape='"')
        WHERE date IS NOT NULL
          AND user IS NOT NULL
          AND LENGTH(TRIM(user)) > 0
          AND strptime(date, '%m/%d/%Y %H:%M:%S') IS NOT NULL
    """).df()
    con.close()
    if m_df.empty:
        return m_df
    parts, seen_user_domains = [], set()
    for ym in sorted(m_df["ym"].unique()):                       # month partitions in order, as in the notebook
        p = m_df[m_df["ym"] == ym].sort_values(["date", "user", "id"]).reset_index(drop=True)
        dom_series = p["domain"].fillna("").astype(str)
        p["domain_category"] = [categorize_domain(d) for d in dom_series]
        p["is_upload"] = p["activity"].astype(str).str.contains("upload", case=False, na=False).astype("int8")
        is_new = []
        for u, d in zip(p["user"], dom_series):
            if d and (u, d) not in seen_user_domains:
                seen_user_domains.add((u, d)); is_new.append(1)
            else:
                is_new.append(0)
        p["is_new_domain_for_user"] = pd.Series(is_new, dtype="int8")
        parts.append(p.drop(columns=["ym"]))
    return pd.concat(parts, ignore_index=True)


def build(csv_path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (tokens, visits). Token features exactly as load_http_events; the parquet of the training run had no
    is_first_upload_to_domain / is_new_domain_global / domain_users_before_log1p / is_off_hours columns, so those are 0 there too."""
    v = visits(csv_path)
    if v.empty:
        return pd.DataFrame(), v
    con = duckdb.connect()
    con.register("v", v)
    df = con.execute("""SELECT "user" AS u, CAST(date AS DATE) AS d, domain_category AS cat, activity AS act,
                               min(date) AS t0, count(*) AS n, sum(is_new_domain_for_user) AS n_new,
                               0 AS n_first_up, 0 AS n_new_glob, 0 AS pop, 0 AS off,
                               count(DISTINCT domain) AS n_dom, list(id ORDER BY date, id) AS ids
                        FROM v GROUP BY 1, 2, 3, 4""").df()
    con.close()
    df["act"] = df["act"].astype(str); df["cat"] = df["cat"].astype(str)
    # request types the model was trained with always get their column (0 when absent from the data)
    acts = sorted(set(TRAINED_ACTS) | set(df["act"].unique().tolist()))
    cats = HTTP_CATS + [c for c in sorted(df["cat"].unique()) if c not in HTTP_CATS]
    X = np.column_stack([np.log1p(df[c].to_numpy(np.float64)) for c in ["n", "n_new", "n_first_up", "n_new_glob", "n_dom"]]
                        + [df["pop"].fillna(0).to_numpy(np.float64), df["off"].fillna(0).to_numpy(np.float64)]
                        + [(df["cat"] == c).to_numpy(np.float64) for c in cats] + [(df["act"] == a_).to_numpy(np.float64) for a_ in acts])
    names = ["n_log1p", "n_new_domain_log1p", "n_first_upload_log1p", "n_new_domain_global_log1p", "n_domains_log1p", "domain_popularity", "off_hours_share"] \
        + [f"cat_{c}" for c in cats] + [f"act_{a_.split()[-1].lower()}" for a_ in acts]
    user = df["u"].astype(str).str.strip().str.split("/").str[-1].str.upper()
    eid = "http_" + user + "_" + pd.to_datetime(df["d"]).dt.strftime("%Y%m%d") + "_" + df["cat"] + "_" + df["act"].str.split().str[-1].str.lower()
    out = pd.DataFrame({"module": "http", "event_id": eid.to_numpy(), "user": user.to_numpy(), "pc": "",
                        "timestamp": pd.to_datetime(df["t0"]).to_numpy(), "activity": (df["act"] + " / " + df["cat"]).to_numpy(),
                        "n_requests": df["n"].to_numpy(), "n_new_domains": df["n_new"].to_numpy(), "n_distinct_domains": df["n_dom"].to_numpy(),
                        "source_ids": df["ids"].map(list).to_numpy()})
    out = pd.concat([out, pd.DataFrame(X.astype(np.float32), columns=names)], axis=1)
    return out.sort_values(["user", "timestamp", "event_id"]).reset_index(drop=True), v
