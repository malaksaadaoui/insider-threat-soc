"""Simulated employees -> spool -> server -> CERT-format CSVs -> the EXISTING preprocessing code (uploaded by the user, copied next to the tests)."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from data_agent.common.metrics import Metrics
from data_agent.common.shipper import Shipper
from data_agent.common.spool import Spool
from data_agent.export.to_cert_csv import DATE_FMT, export
from data_agent.server.app import create_app
from tests.simulate import LOCAL, make_events

UPLOADS = Path(os.environ.get("PREPROC_DIR", "/mnt/user-data/uploads"))
# The three tests below run the user's ORIGINAL preprocessing files (notebooks / scripts as uploaded) on the export. They need
# those files in PREPROC_DIR; without them they are skipped. The same preprocessing is checked on every run by
# tests/test_behavior_agent_preprocessing.py against the reproduction in behavior_agent/preprocess.
needs_uploads = pytest.mark.skipif(not (UPLOADS / "preprocessor.py").exists(),
                                   reason=f"original preprocessing files not found in {UPLOADS} (set PREPROC_DIR)")
TOKEN = "t"


@pytest.fixture(scope="module")
def cert_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rt")
    app = create_app(str(tmp / "raw.db"), TOKEN)
    events = make_events()
    with TestClient(app, base_url="http://testserver") as client:
        spool = Spool(tmp / "spool.db")
        for i in range(0, len(events), 400):
            spool.put(events[i:i + 400])
        sh = Shipper(spool, "http://testserver", TOKEN, "PC-1", Metrics(), client=client)
        while sh.flush_once():
            pass
        assert spool.size() == 0
    out = tmp / "cert"
    sizes = export(tmp / "raw.db", out, tz="Europe/Paris")
    assert sum(sizes.values()) == len(events)
    return out, events


def test_csv_columns_and_formats(cert_dir):
    out, events = cert_dir
    lo = pd.read_csv(out / "logon.csv", dtype=str, keep_default_na=False)
    assert list(lo.columns) == ["id", "date", "user", "pc", "activity"] and set(lo.activity) == {"Logon", "Logoff"}
    ts = pd.to_datetime(lo["date"], format=DATE_FMT, errors="coerce")
    assert ts.notna().all()
    expected = {e.event_id: e.ts_utc.astimezone(LOCAL).strftime(DATE_FMT) for e in events if e.modality == "logon"}
    assert dict(zip(lo.id, lo.date)) == expected                             # local wall-clock time survives the UTC round trip, also across both DST changes
    de = pd.read_csv(out / "device.csv", dtype=str, keep_default_na=False)
    assert list(de.columns) == ["id", "date", "user", "pc", "file_tree", "activity"] and set(de.activity) == {"Connect", "Disconnect"}
    fi = pd.read_csv(out / "file.csv", dtype=str, keep_default_na=False)
    assert {"filename", "activity", "to_removable_media", "from_removable_media"} <= set(fi.columns)
    assert set(fi.to_removable_media) <= {"True", "False"} and fi.filename.str.match(r"^[A-Za-z]:\\").all()
    # file activities are written in the file model's training vocabulary (data_agent/export/to_cert_csv.py SUPPORTED_ACTIVITIES)
    assert "file_copy" in set(fi.activity) and "file_open" in set(fi.activity)       # explorer.exe writes are inferred as copies
    assert set(fi.activity) <= {"file_copy", "file_delete", "file_open", "file_write"}


@needs_uploads
def test_existing_file_preprocessing_runs_on_the_export(cert_dir, tmp_path):
    out, _ = cert_dir
    proj = tmp_path / "proj"; (proj / "src").mkdir(parents=True); (proj / "data").mkdir()
    for src, dst in (("preprocessor.py", "preprocessor.py"), ("features.py", "features.py"), ("encoding__1_.py", "encoding.py")):
        shutil.copy(UPLOADS / src, proj / "src" / dst)
    shutil.copy(out / "file.csv", proj / "data" / "file.csv")
    r = subprocess.run([sys.executable, "-c", "import preprocessor; preprocessor.main()"], cwd=proj / "src", capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
    assert "SUCCESS" in r.stdout and "rejected: 0" in r.stdout
    z = np.load(proj / "data" / "processed" / "file_model_data.npz")
    assert z["train_cat"].shape[0] > 0 and np.isfinite(z["train_num"]).all()


def _cells(nb_name):
    nb = json.load(open(UPLOADS / nb_name))
    return [''.join(c["source"]) for c in nb["cells"]]


@needs_uploads
def test_existing_logon_cleaning_accepts_the_export(cert_dir):
    out, _ = cert_dir
    cells = _cells("logonn-preprocessing__8_.ipynb")
    clean_src = next(c for c in cells if c.lstrip().startswith("def _mask_blank"))
    clean_src = clean_src.split("events, summary = clean_logon(raw)")[0]         # keep the function, skip the print block
    ns = {"pd": pd, "np": np, "REQUIRED_FIELDS": ["date", "user", "pc", "activity"], "VALID_ACTIVITIES": {"Logon", "Logoff"}, "TS_FORMAT": "%m/%d/%Y %H:%M:%S"}
    exec(clean_src, ns)
    raw = pd.read_csv(out / "logon.csv", usecols=["id", "date", "user", "pc", "activity"], dtype={c: "string" for c in ["id", "date", "user", "pc", "activity"]})
    events, summary = ns["clean_logon"](raw)
    assert summary["rows_excluded"] == 0 and summary["rows_kept"] == len(raw)


@needs_uploads
def test_existing_device_loading_accepts_the_export(cert_dir, tmp_path, monkeypatch):
    out, _ = cert_dir
    d = tmp_path / "devwork"; (d / "data").mkdir(parents=True); shutil.copy(out / "device.csv", d / "data" / "device.csv")
    monkeypatch.chdir(d)
    cells = _cells("01_devicesequences_v3__1_.ipynb")
    code = [c for c in cells if c.startswith("# ====") or c.startswith("df_raw = pd.read_csv") or c.startswith("df = df_raw.copy()")]
    ns = {}
    for c in code:
        exec(c.replace("display(", "(").replace("df_raw.head()", ""), ns)
    df = ns["df"]
    assert len(df) == len(pd.read_csv(out / "device.csv")) and set(df.activity) == {"Connect", "Disconnect"} and (df.groupby("period").size() > 0).all()

