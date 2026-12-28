"""One shared dataset: Data Agent collectors + LLM generator -> the same CSVs (one model input), labels kept outside.

The fixture reproduces the live situation: real and generated activity recorded for the SAME account (USER@SARTHARION)
over the SAME days."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from data_agent.export.auto_export import export_to_csv
from behavior_agent.preprocess import fusion
from behavior_agent.simulate.generator import Simulator
from data_agent.export.to_cert_csv import SYNTH_PC, SYNTH_USER, default_labels_path, export
from data_agent.server.store import Store

CSVS = ("logon", "file", "device", "http", "email")


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    d = tmp_path_factory.mktemp("unified")
    real, _, _ = Simulator(11, days=14, file_profile="windows").run()
    syn, truth, _ = Simulator(12, days=14, file_profile="windows", attack="S5_cloud_upload", attack_day=3).run()
    role = dict(zip(truth["event_id"], truth["role"]))                     # the LLM generator stores its label in the payload
    real = [e.model_copy(update={"payload": {k: v for k, v in e.payload.items() if not k.startswith("_")},
                                 "source": "watchdog:test", "event_id": "r" + e.event_id}) for e in real]
    syn = [e.model_copy(update={"source": "llm_agent:test", "event_id": "s" + e.event_id,
                                "payload": {**e.payload, "_label": role.get(e.event_id, "normal"), "_scenario": "S5_cloud_upload"}})
           for e in syn]
    st = Store(d / "raw_events.db"); st.insert_events(real + syn); st.close()
    return d / "raw_events.db"


def _read(d: Path, name: str) -> pd.DataFrame:
    p = d / f"{name}.csv"
    return pd.read_csv(p, dtype=str, keep_default_na=False) if p.exists() else pd.DataFrame()


@pytest.fixture(scope="module")
def exports(db, tmp_path_factory):
    root = tmp_path_factory.mktemp("out")
    sizes = export(db, root / "unified", "UTC", dataset="unified")
    export(db, root / "real", "UTC", dataset="real")
    export(db, root / "synthetic", "UTC", dataset="synthetic")
    return root, sizes


def test_one_dataset_with_both_sources(db, exports):
    root, sizes = exports
    with sqlite3.connect(db) as con:
        n = dict(con.execute("SELECT modality, COUNT(*) FROM raw_events GROUP BY modality").fetchall())
    for m in ("logon", "device", "email"):
        assert sizes[m] == n.get(m, 0)                                      # every event of both sources, one file
    for m in CSVS:
        u = _read(root / "unified", m)
        if len(u):
            assert set(u["user"]) <= {"USER", SYNTH_USER} and set(u["pc"]) <= {"SARTHARION", SYNTH_PC}
    assert {"USER", SYNTH_USER} <= set(_read(root / "unified", "logon")["user"])


def test_real_rows_are_exactly_the_real_only_export(exports):
    root, _ = exports
    for m in CSVS:
        u, r = _read(root / "unified", m), _read(root / "real", m)
        if not len(r):
            continue
        got = u[u["user"] != SYNTH_USER].sort_values("id").reset_index(drop=True)
        pd.testing.assert_frame_equal(got, r.sort_values("id").reset_index(drop=True))   # incl. device file_tree


def test_labels_outside_the_model_input(exports):
    root, _ = exports
    out = root / "unified"
    assert not (out / "labels.csv").exists()
    for m in CSVS:
        cols = set(_read(out, m).columns)
        assert not cols & {"label", "_label", "scenario", "_scenario"}
    lab = pd.read_csv(default_labels_path(out))
    assert lab["id"].str.startswith("s").all() and set(lab["user"]) == {SYNTH_USER}
    assert "malicious" in set(lab["label"]) and "normal" in set(lab["label"])
    for m in CSVS:                                                         # every generated row has a label
        u = _read(out, m)
        if len(u):
            assert set(u.loc[u["user"] == SYNTH_USER, "id"]) <= set(lab["id"])


def test_generated_identity_inside_payloads(exports):
    root, _ = exports
    f = _read(root / "unified", "file")
    s = f[f["user"] == SYNTH_USER]["filename"]
    assert s.str.contains(rf"\\Users\\{SYNTH_USER}\\", regex=True).any()
    assert not s.str.contains(r"\\Users\\USER\\", regex=True).any()
    e = _read(root / "unified", "email")
    if len(e):
        assert not e.loc[e["user"] == SYNTH_USER, "from"].str.lower().str.startswith("user@").any()


def test_labels_path_inside_csv_folder_is_refused(db, tmp_path):
    with pytest.raises(ValueError):
        export(db, tmp_path / "x", "UTC", dataset="unified", labels_out=tmp_path / "x" / "labels.csv")


def test_auto_export_default_is_unified(db, tmp_path):
    counts = export_to_csv(str(db), str(tmp_path / "cert"), "UTC", labels_out=str(tmp_path / "labels" / "labels.csv"))
    assert list(counts) == ["unified"] and (tmp_path / "labels" / "labels.csv").exists()
    assert not (tmp_path / "cert" / "labels.csv").exists()


def test_unified_dataset_is_one_model_input(exports):
    root, _ = exports
    built = fusion.build_all(root / "unified")
    ev = built["events"]
    assert set(ev["user"]) == {"USER", SYNTH_USER}
    bad = {m: v for m, v in fusion.contract_check(ev).items() if v["rows"] and (v["missing"] or not v["all_finite"])}
    assert not bad
