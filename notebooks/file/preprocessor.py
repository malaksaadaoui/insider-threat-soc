"""
File-activity preprocessing: read file.csv -> validate -> features -> chronological split -> encode -> user-day sequences -> save.

features.py builds the event features, encoding.py fits/applies the encoders (TRAIN rows only). This file only orchestrates.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from encoding import CAT_FEATURES, LOG_FEATURES, PAD, UNK, encode, fit_scaler, fit_vocabularies, scaler_file, vocab_file
from features import BINARY_FEATURES, CYCLIC_FEATURES, FEATURE_DOC, HISTORY_FLAGS, build_events

ROOT = Path(__file__).resolve().parents[1]
FILE_CSV = ROOT / "data" / "file.csv"
NPZ, CONFIG, REJECTED = Path("data/processed/file_model_data.npz"), Path("artifacts/preprocessing_config.json"), Path("outputs/rejected_events.csv")

SPLITS = ("train", "val", "test")
SPLIT_CUM_SHARE = (0.60, 0.80)                       # cumulative share of events: train ends at 60%, validation at 80%
COLUMNS = ["id", "date", "user", "pc", "filename", "activity", "to_removable_media", "from_removable_media"]   # `content` is never read
DATE_FORMAT = "%m/%d/%Y %H:%M:%S"
BOOL = {"true": 1, "false": 0}


def main():
    r = process()
    write_outputs(r)
    print_summary(r)
    print_head(r)
    return r

def process():
    df, rejected, stats = load_and_validate()
    df = build_events(df)              
    df, split_rows = assign_split(df)
    train = df[df["split"] == "train"]
    vocabs, scaler = fit_vocabularies(train), fit_scaler(train)           # TRAIN rows only
    cat, num, num_names = encode(df, vocabs, scaler)                      # all rows, using the train fits
    arrays = ragged_layout(df, cat, num)
    check_pipeline(df, arrays, vocabs)
    return dict(df=df, cat=cat, num=num, num_names=num_names, arrays=arrays, vocabs=vocabs, scaler=scaler, rejected=rejected,
                stats=stats, split_rows=split_rows)

def load_and_validate():
    """Read file.csv (raw strings), normalise, and set aside rows that cannot be placed in a sequence."""
    raw = pd.read_csv(FILE_CSV, dtype=str, keep_default_na=False, usecols=lambda c: c in COLUMNS)
    if absent := [c for c in COLUMNS if c not in raw.columns]:
        raise SystemExit(f"file.csv is missing required columns: {absent}")
    ts = pd.to_datetime(raw["date"].str.strip(), format=DATE_FORMAT, errors="coerce")
    user = raw["user"].str.strip().str.upper()
    to, fr = (raw[c].str.strip().str.lower().map(BOOL) for c in ("to_removable_media", "from_removable_media"))
    reason = np.select([ts.isna(), user == "", to.isna() | fr.isna()], ["invalid_timestamp", "empty_user", "invalid_removable_flag"], "")
    bad, ok = reason != "", reason == ""

    rejected = raw.loc[bad, COLUMNS].copy()
    rejected.insert(0, "reason", reason[bad])
    rejected.insert(0, "orig_row", rejected.index)                        # row number in file.csv

    c = raw[ok]
    pc, fn, act = c["pc"].str.strip().str.upper(), c["filename"].str.strip(), c["activity"].str.strip().str.lower()
    df = pd.DataFrame({
        "orig_row": c.index.to_numpy(), "id": c["id"].str.strip().to_numpy(), "timestamp": ts[ok].to_numpy(), "user": user[ok].to_numpy(),
        "pc": pc.where(pc != "", "<MISSING>").to_numpy(), "filename": fn.where(fn != "", "<MISSING>").to_numpy(),
        "activity": act.str.replace(r"\s+", "_", regex=True).where(act != "", "<MISSING>").to_numpy(),
        "to_removable_media": to[ok].astype("int8").to_numpy(), "from_removable_media": fr[ok].astype("int8").to_numpy()})
    stats = dict(raw_rows=len(raw), kept=len(df), rejected=rejected["reason"].value_counts().to_dict(),
                 duplicate_ids=int(df["id"].duplicated().sum()), same_event_fields=int(df.duplicated(["timestamp", "user", "pc", "filename", "activity"]).sum()))
    return df, rejected, stats

def assign_split(df):
    """Chronological split on whole calendar dates (a date never lies in two splits)."""
    daily = df.groupby("calendar_date").size().sort_index()
    share = daily.cumsum() / daily.sum()
    last_train, last_val = (share.index[(share >= q).to_numpy().argmax()] for q in SPLIT_CUM_SHARE)
    d = df["calendar_date"]
    df["split"] = np.select([d <= last_train, d <= last_val], ["train", "val"], "test")
    rows = []
    for s in SPLITS:
        x = df[df["split"] == s]
        if x.empty:
            raise SystemExit(f"split '{s}' is empty: too few days for a 60/20/20 split")
        rows.append(dict(split=s, first_day=str(x.calendar_date.min().date()), last_day=str(x.calendar_date.max().date()), events=len(x),
                         pct_events=round(len(x) / len(df) * 100, 1), users=int(x["user"].nunique()), user_days=int(x["sequence_id"].nunique())))
    return df, rows

def ragged_layout(df, cat, num):
    """Per split: event arrays plus `ptr`; sequence i (one user-day) is rows ptr[i]:ptr[i+1]."""
    arrays = {}
    for s in SPLITS:
        m = (df["split"] == s).to_numpy()
        sub = df.loc[m]
        seq = sub["sequence_id"].to_numpy()
        starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])         # rows are sorted, so a user-day is contiguous
        first = sub.iloc[starts]
        arrays.update({f"{s}_cat": cat[m], f"{s}_num": num[m], f"{s}_ptr": np.r_[starts, len(sub)].astype(np.int64),
                       f"{s}_orig_row": sub["orig_row"].to_numpy(), f"{s}_seq_id": first["sequence_id"].to_numpy().astype(str),
                       f"{s}_seq_user": first["user"].to_numpy().astype(str), f"{s}_seq_date": first["calendar_date"].to_numpy().astype("datetime64[D]")})
    return arrays

def check_pipeline(df, arrays, vocabs):
    """Fail loudly before anything is saved."""
    n_seq = sum(len(arrays[f"{s}_ptr"]) - 1 for s in SPLITS)
    t, users = df["timestamp"].to_numpy(), df["user"].to_numpy()
    same = users[1:] == users[:-1]
    assert (t[1:][same] >= t[:-1][same]).all(), "events not chronological within user"
    assert df["orig_row"].is_unique
    assert df["sequence_id"].nunique() == df.groupby(["user", "calendar_date"]).ngroups == n_seq, "sequence ids are not the user-days"
    assert df.groupby("calendar_date")["split"].nunique().max() == 1, "a calendar date lies in two splits"
    assert sum(len(arrays[f"{s}_cat"]) for s in SPLITS) == len(df) == sum(int(arrays[f"{s}_ptr"][-1]) for s in SPLITS), "events lost"
    assert all(np.isfinite(arrays[f"{s}_num"]).all() for s in SPLITS), "NaN/inf in model arrays"
    no_history = df["has_previous_user_event"] == 0
    assert no_history.sum() == df["user"].nunique(), "exactly one event per user must lack history"
    assert df["gap_prev_s"].isna().equals(no_history) and all(df[c].isna().equals(no_history) for c in HISTORY_FLAGS)

    for k, (name, src) in enumerate(CAT_FEATURES.items()):                  # categorical ids: closed vocabularies fitted on train
        vocab = vocabs[src]
        assert sorted(vocab.values()) == list(range(2, len(vocab) + 2)), f"{name}: ids must be 2..K+1 (0 = PAD, 1 = UNK)"
        id_to_value = np.array(["<PAD>", "<UNK>"] + sorted(vocab, key=vocab.get), dtype=object)
        for s in SPLITS:                                                     # arrays of a split are in df order, so rows line up
            ids, values = arrays[f"{s}_cat"][:, k].astype(np.int64), df.loc[df["split"] == s, src].to_numpy(dtype=object)
            known = ids >= 2
            assert ids.min() >= UNK and ids.max() <= len(vocab) + 1, f"{s}/{name}: invalid id (PAD 0 is never a real event)"
            assert (id_to_value[ids][known] == values[known]).all() and not pd.Series(values[~known]).isin(list(vocab)).any(), f"{s}/{name}: id mismatch"
    assert not (arrays["train_cat"] == UNK).any(), "train categoricals must all be known (vocabularies are fitted on train)"

def make_config(r):
    """Everything needed to train and to encode new data identically (vocabularies included)."""
    arrays, vocabs = r["arrays"], r["vocabs"]
    longest = max(int(np.diff(arrays[f"{s}_ptr"]).max()) for s in SPLITS)
    return {
        "pipeline": {"input": "data/file.csv", "model_data": str(NPZ), "sequence_unit": "user_day",
                     "event_order": ["user", "timestamp", "orig_row"], "max_events_per_sequence": longest},
        "split": {"rule": "chronological_calendar_date", "boundaries": r["split_rows"]},
        "categorical_features": [{"column": i, "name": name, "source": src, "vocab_size": len(vocabs[src]) + 2, "pad_id": PAD, "unk_id": UNK,
                                  **vocab_file(src, vocabs[src])} for i, (name, src) in enumerate(CAT_FEATURES.items())],
        "numeric_features": [{"column": i, "name": name, "definition": FEATURE_DOC[name],
                              "transform": "log1p_winsorised_zscore" if name in LOG_FEATURES else "cyclic" if name in CYCLIC_FEATURES else "binary"}
                             for i, name in enumerate(r["num_names"])],
        "numeric_scaler": scaler_file(r["scaler"]),
        "pc_identity": "not encoded: new PCs are expected at inference; see is_new_pc_for_user / pc_changed_from_prev_event",
        "missing_history": "First observed user event has no previous-event history; early history is left-censored.",
        "content_used": False,
        "arrays": {"{split}_cat": "int16 [events, categorical_features]", "{split}_num": "float32 [events, numeric_features]",
                   "{split}_ptr": "int64 [sequences+1]", "{split}_orig_row": "int64 [events]", "{split}_seq_id": "[sequences]",
                   "{split}_seq_user": "[sequences]", "{split}_seq_date": "datetime64[D] [sequences]"},
    }

def write_outputs(r):
    """Write each file under a temporary name, re-read it, and only then move it over the old version."""
    for rel in (NPZ, CONFIG, REJECTED):
        (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
    tmp_npz, tmp_cfg = ROOT / NPZ.with_suffix(".tmp.npz"), ROOT / (str(CONFIG) + ".tmp")
    try:
        np.savez_compressed(tmp_npz, **r["arrays"])
        with np.load(tmp_npz) as z:                                          # closed before os.replace: Windows locks open files
            assert sorted(z.files) == sorted(r["arrays"]) and all(np.array_equal(z[k], r["arrays"][k]) for k in r["arrays"]), "saved npz differs from computed arrays"
        tmp_cfg.write_text(json.dumps(make_config(r), indent=1, default=str), encoding="utf-8")
        json.loads(tmp_cfg.read_text(encoding="utf-8"))
        os.replace(tmp_npz, ROOT / NPZ)
        os.replace(tmp_cfg, ROOT / CONFIG)
    finally:
        tmp_npz.unlink(missing_ok=True), tmp_cfg.unlink(missing_ok=True)
    if len(r["rejected"]):
        r["rejected"].to_csv(ROOT / REJECTED, index=False)
    else:
        (ROOT / REJECTED).unlink(missing_ok=True)                            # stale file of an earlier run

def print_summary(r):
    s, labels = r["stats"], dict(train="Train", val="Validation", test="Test")
    print(f"\nFILE ACTIVITY PREPROCESSING: SUCCESS\nSource: {FILE_CSV.relative_to(ROOT).as_posix()} | raw rows: {s['raw_rows']:,} | "
          f"kept: {s['kept']:,} | rejected: {s['raw_rows'] - s['kept']:,} {s['rejected']} | duplicate ids: {s['duplicate_ids']:,}")
    for row in r["split_rows"]:
        print(f"  {labels[row['split']]:<11}{row['events']:>10,} events ({row['pct_events']}%)  {row['user_days']:,} user-days  {row['first_day']} -> {row['last_day']}")
    print("  UNK categorical ids: " + " | ".join(f"{s} {int((r['arrays'][f'{s}_cat'] == UNK).sum())}" for s in SPLITS))
    print(f"  Features per event: {len(CAT_FEATURES)} categorical + {len(r['num_names'])} numeric")
    print("  Outputs: " + ", ".join(p.as_posix() for p in (NPZ, CONFIG, *([REJECTED] if len(r["rejected"]) else []))))

#visualization
def print_head(r, n=5):
    """First events of the model-ready data: the ids and numbers the model receives, with readable names."""
    d = r["df"].head(n).reset_index(drop=True)
    head = pd.concat([d[["sequence_id", "user"]], pd.DataFrame(r["cat"][:n], columns=list(CAT_FEATURES)),
                      pd.DataFrame(r["num"][:n], columns=r["num_names"])], axis=1)
    print(f"\nHEAD of the model-ready data (first {n} events):")
    print(head.round(3).T.to_string(header=[f"event {i}" for i in range(n)]))
 
if __name__ == "__main__":
    main()