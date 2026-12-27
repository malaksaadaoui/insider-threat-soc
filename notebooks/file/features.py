
"""
Input columns:
    orig_row, user, timestamp, pc, filename

History features use only the current and earlier events of the same user.
Events must be sorted by user, timestamp, and orig_row.
"""
import numpy as np
import pandas as pd

BINARY_FEATURES = [
    "to_removable_media",
    "from_removable_media",
    "has_previous_user_event",
    "is_new_pc_for_user",
    "is_new_path_for_user",
    "pc_changed_from_prev_event",
]

CYCLIC_FEATURES = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]

HISTORY_FLAGS = [
    "is_new_pc_for_user",
    "is_new_path_for_user",
    "pc_changed_from_prev_event",
]

FEATURE_DOC = {
    "gap_prev_log1p": (
        "Seconds since the user's previous file event, including across midnight."
    ),
    "events_so_far_log1p": (
        "Number of earlier file events by the user on the same calendar day."
    ),
    "t_since_day_first_log1p": (
        "Seconds elapsed since the user's first file event of the day."
    ),
    "hour_sin": "Sine encoding of the time of day.",
    "hour_cos": "Cosine encoding of the time of day.",
    "dow_sin": "Sine encoding of the day of the week.",
    "dow_cos": "Cosine encoding of the day of the week.",
    "to_removable_media": "Raw flag indicating transfer to removable media.",
    "from_removable_media": "Raw flag indicating transfer from removable media.",
    "has_previous_user_event": (
        "1 if the user has an earlier observed event; otherwise 0."
    ),
    "is_new_pc_for_user": (
        "1 if this is the user's first observed use of this PC, "
        "0 if previously used, and NA if the user has no earlier event."
    ),
    "is_new_path_for_user": (
        "1 if this is the user's first observed use of this path, "
        "0 if previously used, and NA if the user has no earlier event."
    ),
    "pc_changed_from_prev_event": (
        "1 if the PC differs from the user's immediately previous event, "
        "0 otherwise, and NA if there is no earlier event."
    ),
}


def build_events(df):
    """Sort events and create all behavioral feature columns."""
    df = df.sort_values(
        ["user", "timestamp", "orig_row"],
        kind="mergesort",
    ).reset_index(drop=True)
    df = add_day_columns(df)
    df = add_history_features(df)
    df = add_path_features(df)
    df = add_time_features(df)
    return df

def add_day_columns(df):
    """Create the calendar date and user-day sequence ID."""
    df["calendar_date"] = df["timestamp"].dt.normalize()
    df["sequence_id"] = ( df["user"] + "_" + df["timestamp"].dt.strftime("%Y%m%d"))
    return df

def add_history_features(df):
    """Create previous-event, daily-position, and PC-history features."""
    # 1. Does this user have an earlier observed event?
    has_prev = df["user"].eq(df["user"].shift())
    df["has_previous_user_event"] = has_prev.astype("int8")
    # 2. Number of earlier events by this user on the same day.
    df["events_so_far_in_day"] = (df.groupby(["user", "calendar_date"],sort=False,).cumcount().astype(np.int32))
    # 3. Seconds elapsed since this user's first event of the day.
    first_event_time = df.groupby(["user", "calendar_date"],sort=False,)["timestamp"].transform("first")
    df["t_since_day_first_s"] = (df["timestamp"] - first_event_time).dt.total_seconds()
    # 4. Seconds since this user's previous event.
    # The first observed event has no previous-event gap.
    df["gap_prev_s"] = (df.groupby("user", sort=False)["timestamp"].diff().dt.total_seconds())
    df.loc[~has_prev, "gap_prev_s"] = np.nan
    # 5. Has this user used this PC before?
    # Events are sorted chronologically within each user.
    new_pc = ~df.duplicated(subset=["user", "pc"])
    # Create the feature directly.
    # The user's first observed event has unknown history.
    df["is_new_pc_for_user"] = pd.Series(new_pc.astype(np.int8),index=df.index,).where(has_prev, pd.NA).astype("Int8")
    # 6. Is this PC different from the user's immediately
    # preceding event, including across midnight?
    previous_pc = df.groupby("user", sort=False)["pc"].shift()
    pc_changed = df["pc"].ne(previous_pc)
    df["pc_changed_from_prev_event"] = pd.Series(pc_changed.astype(np.int8),index=df.index,).where(has_prev, pd.NA).astype("Int8")
    return df

def add_path_features(df):
    """Create file-path characteristics and path-history features."""
    # Parse each unique filename only once.
    paths = pd.Series(df["filename"].unique())
    # This pattern supports a drive root or one folder level.
    # Deeper nested paths are classified as OTHER.
    parts = paths.str.extract(
        r"^[A-Za-z]:\\(?:(?P<folder>[^\\]+)\\)?(?P<base>[^\\]+)$"
    )
    info = pd.DataFrame({"filename": paths})
    info["path_shape"] = np.where(parts["base"].isna(),"OTHER",np.where(parts["folder"].isna(),"ROOT","FOLDER",),)
    info["ext"] = (parts["base"].str.extract(r"\.([^.]+)$")[0].str.lower().fillna("<none>").to_numpy()
    )
    info["folder"] = parts["folder"].str.upper().to_numpy()
    # Handle missing filenames represented by the literal marker.
    missing = info["filename"].eq("<MISSING>")
    info.loc[missing, "path_shape"] = "<MISSING>"
    info.loc[missing, "ext"] = "<MISSING>"
    # Map the parsed information back to every event.
    # Using map preserves the original row order.
    path_shape_map = info.set_index("filename")["path_shape"]
    ext_map = info.set_index("filename")["ext"]
    folder_map = info.set_index("filename")["folder"]
    df["path_shape"] = df["filename"].map(path_shape_map)
    df["ext"] = df["filename"].map(ext_map)
    folder = df["filename"].map(folder_map)
    # Detect paths directly inside a folder named after the user.
    own_folder = folder.eq(df["user"])
    df.loc[own_folder, "path_shape"] = "OWN_FOLDER"
    # Has this user used this exact filename before?
    new_path = ~df.duplicated(
        subset=["user", "filename"]
    )
    # Create the feature directly.
    # Unknown history for a user's first observed event becomes NA.
    has_prev = df["has_previous_user_event"].eq(1)
    df["is_new_path_for_user"] = pd.Series(new_path.astype(np.int8),index=df.index,).where(has_prev, pd.NA).astype("Int8")
    return df

def add_time_features(df):
    """Encode hour and weekday as cyclical sine/cosine features."""
    ts = df["timestamp"]
    # Fractional hour, including seconds.
    tod = (ts.dt.hour+ ts.dt.minute / 60+ ts.dt.second / 3600)
    # Monday = 0, Sunday = 6.
    dow = ts.dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * tod / 24)
    df["hour_cos"] = np.cos(2 * np.pi * tod / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return df
