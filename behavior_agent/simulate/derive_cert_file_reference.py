"""Reference statistics of CERT r6.2 file activity for NORMAL users (the 5 r6.2 insiders excluded)."""
import json, re
import numpy as np, pandas as pd
P = r"C:\Users\User\Desktop\insider-threat-soc"
ins = {"ACM2278", "CMP2946", "PLJ1771", "CDE1846", "MBG3183"}
parts = []
for ch in pd.read_csv(P + r"\file_activity_model\data\file.csv", usecols=["date", "user", "pc", "filename", "activity", "to_removable_media", "from_removable_media"],
                      chunksize=1_000_000):
    parts.append(ch[~ch.user.isin(ins)])
f = pd.concat(parts, ignore_index=True)
f["date"] = pd.to_datetime(f["date"], format="%m/%d/%Y %H:%M:%S")
out = {"n_events": len(f), "n_users": int(f.user.nunique()), "period": [str(f.date.min()), str(f.date.max())]}
out["activity"] = f.activity.value_counts(normalize=True).round(4).to_dict()
ext = f.filename.str.extract(r"\.([^.\\]+)$")[0].str.lower()
out["ext"] = ext.value_counts(normalize=True).round(4).to_dict()
drive = f.filename.str[:2].str.upper()
out["drive"] = drive.value_counts(normalize=True).round(4).head(6).to_dict()
depth = f.filename.str.count(r"\\")
out["path_depth"] = depth.value_counts(normalize=True).sort_index().round(4).to_dict()
for c in ("to_removable_media", "from_removable_media"):
    out[c] = float(f[c].astype(str).eq("True").mean().round(4))
out["activity_x_removable"] = f.groupby("activity")[["to_removable_media", "from_removable_media"]].agg(lambda s: round(float(s.astype(str).eq("True").mean()), 4)).to_dict("index")
d = f.groupby([f.user, f.date.dt.date]).size()
out["events_per_active_user_day"] = d.describe(percentiles=[.1, .25, .5, .75, .9]).round(2).to_dict()
users_days = f.groupby("user").date.agg(lambda s: s.dt.date.nunique())
span = f.groupby("user").date.agg(lambda s: (s.max() - s.min()).days + 1)
out["active_file_days_fraction_per_user"] = (users_days / span).describe(percentiles=[.1, .5, .9]).round(3).to_dict()
out["share_users_with_file_activity_note"] = "only users with at least one file event appear in file.csv"
out["hour"] = f.date.dt.hour.value_counts(normalize=True).sort_index().round(4).to_dict()
out["weekday_share"] = float((f.date.dt.dayofweek < 5).mean().round(4))
out["pcs_per_user"] = f.groupby("user").pc.nunique().describe().round(2).to_dict()
print(json.dumps(out, indent=1, default=str))
json.dump(out, open(r"C:\Users\User\AppData\Local\Temp\claude\s\281628421717\scratchpad\cert_file_stats.json", "w"), indent=1, default=str)
