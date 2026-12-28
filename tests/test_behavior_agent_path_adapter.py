"""Fix 1 (experimental, opt-in): file path adapter. The original preprocessing stays the default and is not modified."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from behavior_agent.preprocess import file as file_mod
from behavior_agent.preprocess import fusion
from behavior_agent.preprocess import path_adapter as A
from behavior_agent.simulate.build import build

CERT_FILE_CSV = Path(r"C:\Users\User\Desktop\insider-threat-soc\file_activity_model\data\file.csv")


@pytest.mark.parametrize("path,user,expected", [
    (r"C:\Users\User\Desktop\report.docx", "USER", "C:\\USER\\{}.doc"),      # own profile -> OWN_FOLDER
    (r"E:\Backup\Vega\data.xlsx", "USER", "E:\\FOLDER\\{}.doc"),               # nested folder, drive kept
    (r"D:\notes.log", "USER", "D:\\{}.txt"),                                  # drive-root file: shape ROOT, extension family
    (r"C:\Users\Other\x.7z", "USER", "C:\\FOLDER\\{}.zip"),                   # another user's profile is not OWN_FOLDER
    (r"C:\a\b\setup.msi", "USER", "C:\\FOLDER\\{}.exe"),
    (r"C:\a\b\model.weird", "USER", "C:\\FOLDER\\{}.weird"),                  # unknown family: kept, stays unknown
])
def test_mapping(path, user, expected):
    out = A.adapt_path(path, user)
    assert out == expected.format(A._token(path))


@pytest.mark.parametrize("path", [r"R:\ABC1234\x.doc", r"C:\x.pdf", "<MISSING>", "", r"\\server\share\a.txt", "relative\\a.txt"])
def test_identity_on_paths_the_original_parser_understands_or_cannot_place(path):
    assert A.adapt_path(path, "ABC1234") == path


def test_one_to_one():
    paths = [r"C:\Users\U\Desktop\a.txt", r"C:\Users\U\Documents\a.txt", r"C:\Users\U\desktop\a.txt", r"E:\a\b\c.pdf"]
    out = [A.adapt_path(p, "U") for p in paths]
    assert len(set(out)) == len(paths) and out == [A.adapt_path(p, "U") for p in paths]


@pytest.mark.skipif(not CERT_FILE_CSV.exists(), reason="CERT file.csv not available")
def test_identity_on_cert_file_csv():
    raw = pd.read_csv(CERT_FILE_CSV, dtype=str, keep_default_na=False, nrows=200_000)
    adapted, original = A.adapt_frame(raw)
    assert adapted.equals(raw) and original.equals(raw["filename"])


@pytest.fixture(scope="module")
def windows_sim(tmp_path_factory):
    d = tmp_path_factory.mktemp("pa") / "t"
    build(d, seed=3, attack="S2_jobsearch_theft", attack_day=10, days=45, file_profile="windows")
    return d / "cert"


def test_adapter_is_opt_in_and_keeps_everything_but_path_inputs(windows_sim):
    ref = file_mod.build(windows_sim / "file.csv")
    ad = file_mod.build(windows_sim / "file.csv", path_adapter=A.VERSION)
    assert ref.attrs["path_adapter"] is None and ad.attrs["path_adapter"] == A.VERSION
    assert ref["event_id"].tolist() == ad["event_id"].tolist()
    assert ref["filename"].tolist() == ad["filename"].tolist()             # reports keep the real path
    assert (ref["path_shape"] == "OTHER").all()                            # reference: nested paths unknown
    assert ad["path_shape"].isin(["FOLDER", "OWN_FOLDER", "ROOT"]).all()
    sh = [c for c in ad if c.startswith("shape_")]
    assert (ad[sh].sum(1) == 1).all()
    ex = [c for c in ad if c.startswith("ext_")]
    assert (ad[ex].sum(1) == 1).mean() > (ref[ex].sum(1) == 1).mean()
    # every input that does not come from the path is identical
    path_cols = set(sh) | set(ex) | {"ext", "path_shape", "adapted_filename"}
    same = [c for c in ref.columns if c not in path_cols]
    pd.testing.assert_frame_equal(ref[same].reset_index(drop=True), ad[same].reset_index(drop=True))


def test_unknown_version_rejected(windows_sim):
    with pytest.raises(ValueError):
        file_mod.build(windows_sim / "file.csv", path_adapter="v999")


def test_fusion_default_unchanged(windows_sim):
    a = fusion.build_all(windows_sim)["events"]
    b = fusion.build_all(windows_sim, path_adapter=None)["events"]
    pd.testing.assert_frame_equal(a, b)


def test_v2_differs_from_v1_only_on_own_profile():
    own, other = r"C:\Users\User\Desktop\a.docx", r"E:\Backup\b\c.xlsx"
    assert A.adapt_path(own, "USER", "path_adapter_v2") == f"C:\FOLDER\{A._token(own)}.doc"
    assert A.adapt_path(other, "USER", "path_adapter_v2") == A.adapt_path(other, "USER", "path_adapter_v1")
