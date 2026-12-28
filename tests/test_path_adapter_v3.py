"""path_adapter_v3: v1 plus Windows path normalisation, network shares, file-type / folder categories for reports, more
extensions mapped by file format, readable surrogate names. Model input identical to v1 wherever v1 already gave a known
shape and extension; CERT paths unchanged; the real path is kept for reports."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from behavior_agent.preprocess import file as file_mod
from behavior_agent.preprocess import fusion
from behavior_agent.preprocess import path_adapter as A
from behavior_agent.simulate.build import build

V3 = "path_adapter_v3"
CERT_FILE_CSV = Path(r"C:\Users\User\Desktop\insider-threat-soc\file_activity_model\data\file.csv")
VOCAB = {"doc", "exe", "jpg", "pdf", "txt", "zip"}


def parsed(path: str, user: str) -> tuple[str, str | None]:
    """(path shape, extension) exactly as the frozen regex in features.py reads them."""
    m = A.ORIGINAL_RX.match(path.strip())
    if not m:
        return "OTHER", None
    folder = m.group("folder")
    shape = "ROOT" if not folder else ("OWN_FOLDER" if folder.upper() == user.upper() else "FOLDER")
    return shape, A._ext(m.group("base"))


def test_registered_and_v1_unchanged():
    assert V3 in A.VERSIONS and A.VERSION == "path_adapter_v1"
    p = r"C:\Users\User\Desktop\report.docx"
    assert A.adapt_path(p, "USER") == "C:\\USER\\" + A._token(p) + ".doc"           # v1 output as before


@pytest.mark.parametrize("variant", [
    r"C:\Users\User\Desktop\Q4 budget.xlsx", "C:/Users/User/Desktop/Q4 budget.xlsx", "\\\\?\\C:\\Users\\User\\Desktop\\Q4 budget.xlsx",
    r'"C:\Users\User\Desktop\Q4 budget.xlsx"', "C:\\\\Users\\User\\\\Desktop\\Q4 budget.xlsx", r"c:\users\user\desktop\Q4 budget.XLSX",
])
def test_spellings_of_one_windows_path_are_one_file(variant):
    ref = A.adapt_path(r"C:\Users\User\Desktop\Q4 budget.xlsx", "USER", V3)
    out = A.adapt_path(variant, "USER", V3)
    assert out.lower() == ref.lower() and out.split("_")[-1] == ref.split("_")[-1]   # same hash -> same file for the model
    assert parsed(out, "USER") == ("OWN_FOLDER", "doc")


def test_network_share_gets_a_shape_the_model_knows():
    out = A.adapt_path("\\\\FIN-SRV\\Budgets\\2024\\Q4\\October_Budget.xlsx", "SYNTH01", V3)
    assert parsed(out, "SYNTH01") == ("FOLDER", "doc")
    assert A.describe("\\\\FIN-SRV\\Budgets\\2024\\Q4\\October_Budget.xlsx", "SYNTH01")["folder_category"] == "NETWORK_SHARE"
    assert A.adapt_path("\\\\server\\share", "U", V3) == "\\\\server\\share"                # no file: not guessed


@pytest.mark.parametrize("path,user,shape,ext,cat", [
    (r"C:\Projects\Pay\src\PaymentProcessor.cs", "U", "FOLDER", "txt", "SOURCE_CODE"),
    (r"C:\Users\U\Projects\App\main.py", "U", "OWN_FOLDER", "exe", "SCRIPT"),               # scripts -> exe, as v1 (.ps1/.bat)
    (r"C:\Projects\Pay\artifacts\Pay.2.1.4.nupkg", "U", "FOLDER", "zip", "PACKAGE"),       # nupkg is a zip container
    (r"C:\Users\U\Downloads\page.html", "U", "OWN_FOLDER", "txt", "WEB"),
    (r"C:\Users\U\Desktop\Cursor.lnk", "U", "OWN_FOLDER", "lnk", "SHORTCUT"),               # no CERT counterpart: unknown
    (r"C:\Database\customers.db", "U", "FOLDER", "db", "DATABASE"),
    (r"C:\Design\blade.dwg", "U", "FOLDER", "dwg", "CAD"),
    (r"C:\Users\U\Desktop\README", "U", "OWN_FOLDER", None, "NONE"),
])
def test_extension_mapping_by_file_format(path, user, shape, ext, cat):
    out = A.adapt_path(path, user, V3)
    assert parsed(out, user) == (shape, ext)
    assert A.describe(path, user)["file_category"] == cat


def test_same_model_input_as_v1_wherever_v1_was_already_readable():
    paths = [r"C:\Users\U\Desktop\a.docx", r"C:\Users\U\Documents\Sub\b.xlsx", r"E:\Backup\Vega\c.pptx", r"D:\notes.log",
             r"C:\Users\Other\x.7z", r"C:\a\b\setup.msi", r"R:\ABC\x.doc", r"C:\x.pdf", r"C:\Temp\d.csv", r"E:\img.png",
             r"C:\Program Files\App\run.exe", r"C:\Users\U\AppData\Local\Temp\e.zip"]
    for p in paths:
        s1, e1 = parsed(A.adapt_path(p, "U"), "U")
        assert s1 != "OTHER" and e1 in VOCAB
        assert parsed(A.adapt_path(p, "U", V3), "U") == (s1, e1), p
    for e, fam in A.EXT_FAMILY.items():                                                    # every v1 mapping kept
        assert A.EXT_MODEL_V3[e] == fam


def test_readable_names_keep_the_original_extension_and_stay_one_to_one():
    a = A.adapt_path(r"C:\Projects\Phoenix\BOM_Master.xlsx", "U", V3)
    b = A.adapt_path(r"C:\Users\U\AppData\Local\Temp\exfil\BOM_Master.xlsx", "U", V3)
    assert "BOM_Master_xlsx_" in a and "BOM_Master_xlsx_" in b and a != b                # staging copy is a new path
    names = {A.adapt_path(rf"C:\p{i}\q\same.txt", "U", V3) for i in range(200)}
    assert len(names) == 200


@pytest.mark.parametrize("path", [r"R:\ABC1234\x.doc", r"C:\x.pdf", "<MISSING>", "", "relative\\a.txt"])
def test_identity_where_nothing_needs_changing(path):
    assert A.adapt_path(path, "ABC1234", V3) == path


@pytest.mark.parametrize("path,user,folder", [
    (r"C:\Users\U\Desktop\a.txt", "U", "OWN_PROFILE_DESKTOP"), (r"C:\Users\U\AppData\Local\Temp\x\a.txt", "U", "OWN_PROFILE_TEMP"),
    (r"C:\Users\U\OneDrive - Corp\a.txt", "U", "OWN_PROFILE_ONEDRIVE"), (r"C:\Users\Bob\Documents\a.txt", "U", "OTHER_USER_PROFILE"),
    (r"C:\Users\Public\a.txt", "U", "PUBLIC_PROFILE"), (r"C:\Program Files (x86)\App\a.exe", "U", "PROGRAM_FILES"),
    (r"C:\Windows\Temp\a.tmp", "U", "WINDOWS_TEMP"), (r"C:\$Recycle.Bin\S-1\a.txt", "U", "RECYCLE_BIN"),
    (r"E:\a.txt", "U", "DRIVE_ROOT"), (r"R:\ACM2278\x.doc", "ACM2278", "OWN_FOLDER"), (r"C:\Projects\a.txt", "U", "OTHER_FOLDER"),
])
def test_folder_categories(path, user, folder):
    assert A.describe(path, user)["folder_category"] == folder


@pytest.mark.skipif(not CERT_FILE_CSV.exists(), reason="CERT file.csv not available")
def test_cert_paths_unchanged():
    raw = pd.read_csv(CERT_FILE_CSV, dtype=str, keep_default_na=False, nrows=200_000)
    adapted, _ = A.adapt_frame(raw, V3)
    assert adapted.equals(raw)


@pytest.fixture(scope="module")
def windows_sim(tmp_path_factory):
    d = tmp_path_factory.mktemp("pa3") / "t"
    build(d, seed=3, attack="S2_jobsearch_theft", attack_day=10, days=45, file_profile="windows")
    return d / "cert" / "file.csv"


def test_pipeline_model_input_equals_v1_and_reports_get_categories(windows_sim):
    o1 = file_mod.build(windows_sim, path_adapter="path_adapter_v1")
    o3 = file_mod.build(windows_sim, path_adapter=V3)
    m1, m3 = fusion.to_model_frame("file", o1), fusion.to_model_frame("file", o3)
    assert list(m1.columns) == list(m3.columns)
    cols = [c for c in m1.columns if c not in ("module", "event_id", "user", "timestamp", "pc")]
    assert np.allclose(m1[cols].to_numpy(float), m3[cols].to_numpy(float), equal_nan=True)
    assert o3["filename"].tolist() == o1["filename"].tolist()                                # real path kept
    assert o3["adapted_filename"].str.contains(r"_(?:docx|xlsx|pptx|pdf|zip|png|csv|txt)_").all()
    assert set(o3["file_category"]) <= set(A.FILE_TYPES) | {"NONE", "UNKNOWN"}
    assert o3["folder_category"].notna().all()
    assert (o3["original_ext"] == o3["filename"].str.extract(r"\.([^.\\]+)$")[0].str.lower()).all()
    assert "file_category" not in m3.columns                                                 # never a model input
