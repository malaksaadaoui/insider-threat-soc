"""device.csv file_tree rule (CERT convention): a Connect row lists the device's content (never empty), a Disconnect row
is always empty. The collector takes the snapshot at Connect; the exporter falls back to the session's folders, then to
the drive root, for events without a snapshot (older collector versions, simulated / LLM events)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from data_agent.collectors.device_agent import snapshot_file_tree
from data_agent.export.to_cert_csv import export
from data_agent.server.store import Store
from data_agent.common.envelope import Event, make_event_id

T0 = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)


def ev(i, modality, activity, minutes, payload, user="U1", host="PC-1"):
    return Event(event_id=make_event_id("t", i), modality=modality, host=host, user=user, ts_utc=T0 + timedelta(minutes=minutes),
                 activity=activity, source="test", payload=payload)


def test_snapshot_lists_root_and_folders_counts_files(tmp_path):
    for p in ["Backup/Nova", "Backup/Orion/old", "System Volume Information"]:
        (tmp_path / p).mkdir(parents=True)
    (tmp_path / "a.docx").write_text("x"); (tmp_path / "Backup" / "Nova" / "b.xlsx").write_text("x")
    t = snapshot_file_tree(str(tmp_path))
    names = [p.rstrip("\\").split("\\")[-1] for p in t["file_tree"][1:]]
    assert t["file_tree"][0].endswith("\\")                                  # drive root first
    assert sorted(names) == ["Backup", "Nova", "Orion", "old"]               # every folder, system folder skipped
    assert t["file_tree_files"] == 2 and not t["file_tree_truncated"]        # files counted, not listed
    capped = snapshot_file_tree(str(tmp_path), max_paths=2)
    assert len(capped["file_tree"]) == 2 and capped["file_tree_truncated"]


def test_export_connect_full_disconnect_empty(tmp_path):
    events = [
        # session 1: collector snapshot recorded at Connect
        ev(1, "device", "Connect", 0, {"drive": "E:", "file_tree": ["E:\\", "E:\\Backup", "E:\\Photos"]}),
        ev(2, "file", "File Copy", 2, {"path": "E:\\Backup\\r.docx", "drive": "E:", "to_removable": True}),
        ev(3, "device", "Disconnect", 5, {"drive": "E:", "file_tree": []}),
        # session 2: no snapshot (older collector / generator) -> folders of the session's file events
        ev(4, "device", "Connect", 60, {"drive": "E:"}),
        ev(5, "file", "File Copy", 62, {"path": "E:\\Work\\Q3\\x.xlsx", "drive": "E:", "to_removable": True}),
        ev(6, "device", "Disconnect", 65, {"drive": "E:"}),
        # session 3: no snapshot, no file event -> the drive root
        ev(7, "device", "Connect", 120, {"drive": "F:"}),
        ev(8, "device", "Disconnect", 125, {"drive": "F:", "file_tree": ["F:\\", "F:\\leftover"]}),   # must still be empty
    ]
    db = tmp_path / "raw.db"; st = Store(db); st.insert_events(events); st.close()
    export(db, tmp_path / "cert", "UTC", dataset="all")
    d = pd.read_csv(tmp_path / "cert" / "device.csv", dtype=str, keep_default_na=False).set_index("id")
    tree = {e.event_id: d.loc[e.event_id, "file_tree"] for e in events if e.modality == "device"}
    assert tree[events[0].event_id] == "E:\\;E:\\Backup;E:\\Photos"
    assert tree[events[3].event_id] == "E:\\Work\\Q3"
    assert tree[events[6].event_id] == "F:\\"
    assert all(tree[e.event_id] == "" for e in events if e.activity == "Disconnect")
