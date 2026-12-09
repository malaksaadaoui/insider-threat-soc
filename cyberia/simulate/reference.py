"""Reference distributions for the simulator. CERT r6.2 is used ONLY as a statistical reference for what normal office
activity looks like; it is never the identity or the personal history of USER.

Sources (each number below cites one):
  [F]  raw CERT r6.2 file.csv, normal users only (the 5 r6.2 insiders removed): cert_file_reference.json, produced by
       derive_cert_file_reference.py from C:/Users/User/Desktop/insider-threat-soc/file_activity_model/data/file.csv
  [V]  fusion config.json scaler, module "volume" (mean of log1p(daily count) over active user-days, CERT fit period)
  [E]  notebooks_preprocessing/mail/email_event_feature_spec.json scaler (raw units) and fusion scaler "email"
  [H]  fusion config.json scaler, module "http" (token = user, day, category, request type)
  [L]  user_logon_profiles (1).parquet / user_logoff_causal_profiles.parquet, __GLOBAL__ rows (population per rank)
  [D]  notebooks_preprocessing/device/sequences.json scaler (device, raw units)
Limitations: raw CERT logon / device / email / http logs are NOT on this machine, so for those sources only the summary
statistics stored in the frozen artifacts are available (means / medians / MADs, not full joint distributions). The personal
habits of the simulated employee are drawn around these population values, so every seed is a different plausible employee."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FILE = json.loads((Path(__file__).with_name("cert_file_reference.json")).read_text(encoding="utf-8"))

# ---- authentication [L] [V] ----
LOGON_RANK1_MINUTE, LOGON_RANK1_MAD = 477.0, 21.0          # [L] __GLOBAL__ Logon rank 1: 07:57, MAD 21 min
LOGOFF_RANK1_MINUTE, LOGOFF_RANK1_MAD = 1048.0, 50.0       # [L] __GLOBAL__ Logoff rank 1 (retrospective): 17:28, MAD 50 min
SECOND_LOGON_SHARE = 188969 / 591951                      # [L] days with a rank-2 logon / days with a rank-1 logon = 0.32
SECOND_LOGON_MINUTE, SECOND_LOGON_MAD = 754.65, 59.8      # [L] __GLOBAL__ Logon rank 2: 12:35, MAD 60 min
# [L] days with a rank-2 Logoff / days with a rank-2 Logon = 48953 / 188969 = 0.26: a return from a break is usually a Logon
# WITHOUT a preceding Logoff (a Windows unlock, 4624 LogonType 7, which the live logon collector also records as "Logon")
BREAK_WITH_LOGOFF_SHARE = 48953 / 188969
AUTH_EVENTS_PER_DAY_LOG1P = 1.23                          # [V] authentication_n_day_log1p: ~2.4 events per active day

# ---- email [E] [V] ----
EMAIL_PER_DAY_LOG1P = 1.971                               # [V] email_n_day_log1p: ~6 per active day
EMAIL_SEND_SHARE = 0.345                                  # [E] is_send
EMAIL_RECIPIENTS_LOG1P = 1.057                            # [E] n_recipients_log1p mean: ~1.9 recipients
EMAIL_EXTERNAL_SHARE = 0.382                              # [E] has_external
EMAIL_BCC_SHARE = 0.021                                   # [E] has_bcc
EMAIL_ATTACHMENT_SHARE = 0.233                            # [E] has_attachment
EMAIL_SIZE_LOG1P_MEAN, EMAIL_SIZE_LOG1P_STD = 11.125, 1.670   # [E] size_log1p (bytes)

# ---- http [H] [V] ----
HTTP_TOKENS_PER_DAY_LOG1P = 0.934                         # [V] http_n_day_log1p
HTTP_REQ_PER_TOKEN_LOG1P = 3.018                          # [H] n_log1p: ~20 requests per token
HTTP_CAT_SHARE = {"cloud_storage": 0.174, "job_search": 0.175, "other": 0.652}     # [H] share of tokens
HTTP_ACT_SHARE = {"WWW Download": 0.035, "WWW Upload": 0.029, "WWW Visit": 0.935}  # [H] share of tokens

# ---- device [D] [V] ----
DEVICE_SESSION_LOG = 2.444                                # [D] session_log mean (log minutes): median session ~11 min
DEVICE_PER_DAY_LOG1P = 0.276                              # [V] device_n_day_log1p (most user-days have none)
FILE_ACTIVE_DAY_FRACTION_MEDIAN = FILE["active_file_days_fraction_per_user"]["50%"]   # [F] 0.114
FILE_EVENTS_PER_ACTIVE_DAY_MEDIAN = FILE["events_per_active_user_day"]["50%"]         # [F] 3

# ---- file [F] ----
FILE_ACTIVITY = FILE["activity"]                          # copy .36, open .33, delete .19, write .12
FILE_REMOVABLE_BY_ACTIVITY = FILE["activity_x_removable"] # write -> to removable; delete -> from removable; ...
FILE_EXT = FILE["ext"]                                    # doc .57, pdf .23, zip .06, jpg .06, txt .06, exe .02
FILE_PATH_DEPTH = {int(k): v for k, v in FILE["path_depth"].items()}   # 1: 0.285, 2: 0.715 (R:\x.doc, R:\dir\x.doc)

# Modern Windows paths as recorded by the live Data Agent (NOT a CERT statistic; used by file_profile="windows" to measure the
# vocabulary gap of the frozen file preprocessing)
WINDOWS_EXT = {"docx": 0.30, "xlsx": 0.25, "pdf": 0.20, "pptx": 0.08, "txt": 0.05, "zip": 0.05, "png": 0.04, "csv": 0.03}


def lognormal_from_log1p_mean(rng: np.random.Generator, log1p_mean: float, sigma: float = 0.35) -> float:
    """Personal daily rate whose log1p is centred on the population mean (sigma = spread BETWEEN employees)."""
    return float(np.expm1(max(0.0, rng.normal(log1p_mean, sigma))))
