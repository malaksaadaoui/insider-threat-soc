"""Email (email.csv, CERT r6.2 layout) -> causal per-email features, ported from `email_preprocessing_events_causal.ipynb`
(sections 16.0-16.3: same DuckDB SQL). Only differences: INTERNAL_DOMAIN is the monitored organisation's domain (decided for the
deployment), and the z-score parameters are read from the notebook's email_event_feature_spec.json instead of being refitted."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from behavior_agent import artifacts

BUSINESS_HOURS_START = 8
BUSINESS_HOURS_END = 18
LARGE_EMAIL_BYTES = 1_000_000

EMAIL_EVENT_FEATURES = [
    'minute_sin', 'minute_cos', 'dow_sin', 'dow_cos', 'is_weekend', 'is_after_hours',
    'is_send',
    'n_recipients_log1p', 'n_external_log1p', 'external_ratio', 'has_external',
    'n_ext_domains_log1p', 'n_bcc_log1p', 'has_bcc',
    'n_attachments_log1p', 'has_attachment', 'size_log1p', 'is_large',
    'n_novel_recipients_log1p', 'n_novel_external_log1p', 'has_novel_recipient', 'novel_ratio',
    'gap_prev_log1p', 'has_prev_event', 'events_so_far_log1p', 'user_history_log1p',
    'pc_changed_from_prev_event',
]
EMAIL_EVENT_SCALE_COLS = [
    'n_recipients_log1p', 'n_external_log1p', 'n_ext_domains_log1p', 'n_bcc_log1p',
    'n_attachments_log1p', 'size_log1p', 'n_novel_recipients_log1p', 'n_novel_external_log1p',
    'gap_prev_log1p', 'events_so_far_log1p', 'user_history_log1p',
]
EMAIL_VALID_MASK_COL = {'gap_prev_log1p': 'has_prev_event'}
SCALED_NAMES = [f'{c}_scaled' if c in EMAIL_EVENT_SCALE_COLS else c for c in EMAIL_EVENT_FEATURES]
RAW_KEEP = ['n_recipients', 'n_external', 'n_bcc', 'n_attachments', 'size_bytes', 'n_novel_recipients', 'n_novel_external']


def email_event_sql(src: str, internal_domain: str) -> str:
    """Section 16.2, unchanged (INTERNAL_DOMAIN is a parameter)."""
    INTERNAL_DOMAIN = internal_domain
    return f'''
WITH e AS (SELECT * FROM {src}),
r_raw AS (
    SELECT ord, user_id, ts, 'to'  AS field, unnest(regexp_split_to_array(to_, '[;,\\s]+')) AS addr FROM e
    UNION ALL
    SELECT ord, user_id, ts, 'cc'  AS field, unnest(regexp_split_to_array(cc,  '[;,\\s]+')) AS addr FROM e
    UNION ALL
    SELECT ord, user_id, ts, 'bcc' AS field, unnest(regexp_split_to_array(bcc, '[;,\\s]+')) AS addr FROM e
),
r AS (
    SELECT r_raw.ord, r_raw.user_id, r_raw.ts, r_raw.field, lower(trim(r_raw.addr)) AS addr
    FROM r_raw LEFT JOIN email_own o ON o.user_id = r_raw.user_id
    WHERE r_raw.addr LIKE '%@%'
      AND (o.own_addr IS NULL OR lower(trim(r_raw.addr)) <> o.own_addr)
),
ru AS (
    SELECT ord, any_value(user_id) AS user_id, any_value(ts) AS ts, addr,
           NOT (split_part(addr, '@', 2) = '{INTERNAL_DOMAIN}'
                OR split_part(addr, '@', 2) LIKE '%.{INTERNAL_DOMAIN}') AS is_ext
    FROM r GROUP BY ord, addr
),
rn AS (
    SELECT *, row_number() OVER (PARTITION BY user_id, addr ORDER BY ts, ord) = 1 AS is_novel
    FROM ru
),
per_email AS (
    SELECT ord,
           count(*)                                                    AS n_recipients,
           count(*) FILTER (WHERE is_ext)                              AS n_external,
           count(DISTINCT split_part(addr, '@', 2)) FILTER (WHERE is_ext) AS n_ext_domains,
           count(*) FILTER (WHERE is_novel)                            AS n_novel,
           count(*) FILTER (WHERE is_novel AND is_ext)                 AS n_novel_external
    FROM rn GROUP BY ord
),
per_bcc AS (SELECT ord, count(DISTINCT addr) AS n_bcc FROM r WHERE field = 'bcc' GROUP BY ord),
w AS (
    SELECT e.*,
           lag(ts) OVER u                    AS prev_ts,
           lag(pc) OVER u                    AS prev_pc,
           row_number() OVER u - 1           AS n_before_user,
           row_number() OVER d - 1           AS n_before_day,
           CASE WHEN try_cast(attachments AS DOUBLE) IS NOT NULL THEN try_cast(attachments AS DOUBLE)
                ELSE len(regexp_extract_all(attachments, '[^;]*[^;\\s][^;]*')) END AS n_attach
    FROM e
    WINDOW u AS (PARTITION BY user_id ORDER BY ts, ord),
           d AS (PARTITION BY user_id, CAST(ts AS DATE) ORDER BY ts, ord)
)
SELECT
    w.ord, w.id, w.user_id, w.pc, w.ts AS timestamp, w.activity AS event_type,
    sin(2*pi()*(hour(w.ts)*60 + minute(w.ts))/1440)                    AS minute_sin,
    cos(2*pi()*(hour(w.ts)*60 + minute(w.ts))/1440)                    AS minute_cos,
    sin(2*pi()*(isodow(w.ts)-1)/7)                                     AS dow_sin,
    cos(2*pi()*(isodow(w.ts)-1)/7)                                     AS dow_cos,
    (isodow(w.ts) >= 6)::INT                                           AS is_weekend,
    (hour(w.ts) < {BUSINESS_HOURS_START} OR hour(w.ts) >= {BUSINESS_HOURS_END})::INT AS is_after_hours,
    (lower(w.activity) = 'send')::INT                                  AS is_send,
    ln(1 + coalesce(p.n_recipients, 0))                                AS n_recipients_log1p,
    ln(1 + coalesce(p.n_external, 0))                                  AS n_external_log1p,
    coalesce(p.n_external, 0) / greatest(coalesce(p.n_recipients, 0), 1) AS external_ratio,
    (coalesce(p.n_external, 0) > 0)::INT                               AS has_external,
    ln(1 + coalesce(p.n_ext_domains, 0))                               AS n_ext_domains_log1p,
    ln(1 + coalesce(b.n_bcc, 0))                                       AS n_bcc_log1p,
    (coalesce(b.n_bcc, 0) > 0)::INT                                    AS has_bcc,
    ln(1 + w.n_attach)                                                 AS n_attachments_log1p,
    (w.n_attach > 0)::INT                                              AS has_attachment,
    ln(1 + greatest(w.size_bytes, 0))                                  AS size_log1p,
    (w.size_bytes >= {LARGE_EMAIL_BYTES})::INT                         AS is_large,
    ln(1 + coalesce(p.n_novel, 0))                                     AS n_novel_recipients_log1p,
    ln(1 + coalesce(p.n_novel_external, 0))                            AS n_novel_external_log1p,
    (coalesce(p.n_novel, 0) > 0)::INT                                  AS has_novel_recipient,
    coalesce(p.n_novel, 0) / greatest(coalesce(p.n_recipients, 0), 1) AS novel_ratio,
    CASE WHEN w.prev_ts IS NULL THEN 0
         ELSE ln(1 + greatest(epoch(w.ts) - epoch(w.prev_ts), 0)) END  AS gap_prev_log1p,
    (w.prev_ts IS NOT NULL)::INT                                       AS has_prev_event,
    ln(1 + w.n_before_day)                                             AS events_so_far_log1p,
    ln(1 + w.n_before_user)                                            AS user_history_log1p,
    (w.prev_pc IS NOT NULL AND w.prev_pc <> w.pc)::INT                 AS pc_changed_from_prev_event,
    coalesce(p.n_recipients, 0) AS n_recipients, coalesce(p.n_external, 0) AS n_external,
    coalesce(b.n_bcc, 0) AS n_bcc, w.n_attach AS n_attachments, w.size_bytes,
    coalesce(p.n_novel, 0) AS n_novel_recipients, coalesce(p.n_novel_external, 0) AS n_novel_external
FROM w
LEFT JOIN per_email p ON p.ord = w.ord
LEFT JOIN per_bcc  b ON b.ord = w.ord
ORDER BY w.ord
'''


def build(csv_path, internal_domain: str | None = None) -> pd.DataFrame:
    a = artifacts.load()
    dom = (internal_domain or artifacts.INTERNAL_DOMAIN).lower()
    con = duckdb.connect()
    path = str(csv_path).replace("\\", "/")
    # ---- section 16.1 ----
    con.execute(f'''
CREATE OR REPLACE TABLE email_raw AS
SELECT DISTINCT
       trim(id)                                          AS id,
       try_strptime(trim(date), '%m/%d/%Y %H:%M:%S')     AS ts,
       upper(trim("user"))                               AS user_id,
       trim(pc)                                          AS pc,
       coalesce("to", '')                                AS to_,
       coalesce(cc, '')                                  AS cc,
       coalesce(bcc, '')                                 AS bcc,
       lower(trim("from"))                               AS from_,
       trim(activity)                                    AS activity,
       coalesce(try_cast(size AS DOUBLE), 0)             AS size_bytes,
       coalesce(attachments, '')                         AS attachments
FROM read_csv('{path}', all_varchar=true, header=true, delim=',', quote='"', escape='"', max_line_size=20000000)
''')
    con.execute('''
CREATE OR REPLACE TABLE email_src AS
SELECT row_number() OVER (ORDER BY ts, id) AS ord, *
FROM email_raw
WHERE ts IS NOT NULL AND user_id IS NOT NULL AND user_id <> ''
''')
    con.execute('''
CREATE OR REPLACE TABLE email_own AS
SELECT user_id, mode(from_) AS own_addr
FROM email_src WHERE lower(activity) = 'send' AND from_ LIKE '%@%'
GROUP BY user_id
''')
    ev = con.execute(email_event_sql("email_src", dom)).df()
    con.close()
    if ev.empty:
        return pd.DataFrame()
    # ---- section 16.3 (scaling with the saved fit-block parameters) ----
    ev = ev.rename(columns={'user_id': 'user'})
    ev['timestamp'] = pd.to_datetime(ev['timestamp'])
    sc = a.email_spec["scaler"]
    assert list(a.email_spec["scale_cols"]) == EMAIL_EVENT_SCALE_COLS and list(a.email_spec["features"]) == EMAIL_EVENT_FEATURES
    for c in EMAIL_EVENT_SCALE_COLS:
        valid = ev[EMAIL_VALID_MASK_COL[c]].eq(1) if c in EMAIL_VALID_MASK_COL else pd.Series(True, index=ev.index)
        ev[f'{c}_scaled'] = np.where(valid, (ev[c] - sc[c]['mean']) / sc[c]['std'], 0.0).astype(np.float32)
    for c in EMAIL_EVENT_FEATURES:
        ev[c] = ev[c].astype(np.float32)
    out = pd.DataFrame({"module": "email", "event_id": ev["id"].astype(str).to_numpy(), "user": ev["user"].astype(str).to_numpy(),
                        "pc": ev["pc"].astype(str).to_numpy(), "timestamp": ev["timestamp"].to_numpy(),
                        "activity": ev["event_type"].astype(str).to_numpy()})
    for n in SCALED_NAMES:
        out[n] = ev[n].to_numpy(np.float32)
    for c in EMAIL_EVENT_SCALE_COLS:
        out[f"raw_{c}"] = ev[c].to_numpy(np.float32)
    for c in RAW_KEEP:
        out[c] = ev[c].to_numpy()
    return out
