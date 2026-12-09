"""Experimental, versioned file-path adapter (fix 1: nested Windows paths).

The frozen file preprocessing (notebooks_preprocessing/file/features.py, NOT changed) only parses `X:\\file` and `X:\\DIR\\file`
(the only shapes in CERT r6.2). A live Windows path such as `C:\\Users\\User\\Desktop\\a.txt` therefore becomes path shape
OTHER and extension `<none>`, i.e. unknown to the model on both inputs.

This adapter rewrites the `filename` column of file.csv BEFORE the unchanged preprocessing, into a CERT-shaped surrogate
that carries exactly the information the frozen features read from a path:

* path shape  ROOT       `X:\\file`                      -> `X:\\<id>.<ext>`
              OWN_FOLDER  anything under `\\Users\\<user>\\` -> `C:\\<USER>\\<id>.<ext>`   (folder == user, as in features.py)
              FOLDER      any other folder (any depth)  -> `X:\\FOLDER\\<id>.<ext>`  (drive letter kept)
* extension   mapped to the training vocabulary family (EXT_FAMILY); an extension without a family is kept as is and stays
              unknown (unk id), never guessed.
* identity    `<id>` = hash of the original path string, so two different originals never share a surrogate and the same
              original always gets the same one: `is_new_path_for_user` (first (user, filename) pair) is unchanged.

Paths the original parser already understands keep their shape and folder; only an extension outside the vocabulary that
has a family gets a surrogate name (`<id>.<family>`). CERT paths (vocabulary extensions only) are therefore unchanged, and so are `<MISSING>`/empty
filenames and anything that is not a drive path. The original path is kept by the caller for evidence and reports.
Nothing here is fitted on scores or labels; the mapping is a fixed, documented table (VERSION)."""
from __future__ import annotations

import hashlib
import re

import pandas as pd

VERSION = "path_adapter_v1"
# v2 (user proposal, for comparison only): identical to v1 except that files in the employee's own profile become FOLDER
# (no OWN_FOLDER), i.e. only "is it in some folder" is kept.
VERSIONS = ("path_adapter_v1", "path_adapter_v2")

# Same regex as features.add_path_features: a path it matches is left unchanged.
ORIGINAL_RX = re.compile(r"^[A-Za-z]:\\(?:(?P<folder>[^\\]+)\\)?(?P<base>[^\\]+)$")
DRIVE_RX = re.compile(r"^(?P<drive>[A-Za-z]):\\(?P<rest>.*)$")

# Training vocabulary: doc, exe, jpg, pdf, txt, zip. Families by file format, not by score.
EXT_FAMILY = {
    # documents (CERT 'doc' = office document)
    "doc": "doc", "docx": "doc", "docm": "doc", "dot": "doc", "dotx": "doc", "odt": "doc", "rtf": "doc",
    "xls": "doc", "xlsx": "doc", "xlsm": "doc", "ods": "doc", "ppt": "doc", "pptx": "doc", "pptm": "doc", "odp": "doc",
    "pdf": "pdf",
    # plain text
    "txt": "txt", "log": "txt", "csv": "txt", "md": "txt", "json": "txt", "xml": "txt", "ini": "txt", "cfg": "txt",
    # images
    "jpg": "jpg", "jpeg": "jpg", "png": "jpg", "gif": "jpg", "bmp": "jpg", "tif": "jpg", "tiff": "jpg", "webp": "jpg",
    # archives
    "zip": "zip", "7z": "zip", "rar": "zip", "tar": "zip", "gz": "zip", "tgz": "zip", "bz2": "zip", "cab": "zip",
    # executables and scripts
    "exe": "exe", "msi": "exe", "bat": "exe", "cmd": "exe", "ps1": "exe", "com": "exe", "scr": "exe", "vbs": "exe",
    "dll": "exe", "jar": "exe",
}


def _ext(base: str) -> str | None:
    m = re.search(r"\.([^.\\]+)$", base)
    return m.group(1).lower() if m else None


def _token(path: str) -> str:
    return "P" + hashlib.sha1(path.encode("utf-8")).hexdigest()[:16].upper()


def adapt_path(path: str, user: str, version: str = VERSION) -> str:
    """One path -> CERT-shaped surrogate (or the path itself when the original parser already understands it)."""
    p = path.strip()
    if not p or p == "<MISSING>":
        return path
    o = ORIGINAL_RX.match(p)
    if o:                                                        # shape already understood: only the extension may need a family
        ext = _ext(o.group("base"))
        fam = EXT_FAMILY.get(ext) if ext else None
        if fam is None or fam == ext:
            return path                                          # CERT vocabulary or no family: unchanged
        head = p[: o.start("base")]
        return f"{head}{_token(p)}.{fam}"
    m = DRIVE_RX.match(p)
    if not m:
        return path                                              # UNC / relative: not guessed, stays OTHER
    parts = [x for x in m.group("rest").split("\\") if x]
    if not parts:
        return path
    base, dirs = parts[-1], parts[:-1]
    ext = _ext(base)
    fam = EXT_FAMILY.get(ext, ext) if ext else None
    name = _token(p) + (f".{fam}" if fam else "")
    u = user.strip().upper()
    low = [d.upper() for d in dirs]
    if version == "path_adapter_v1" and len(low) >= 2 and low[0] == "USERS" and low[1] == u:
        return f"C:\\{u}\\{name}"                                # inside the employee's own profile
    if not dirs:
        return f"{m.group('drive').upper()}:\\{name}"
    folder = "FOLDER" if u != "FOLDER" else "DIR"
    return f"{m.group('drive').upper()}:\\{folder}\\{name}"


def adapt_frame(raw: pd.DataFrame, version: str = VERSION) -> tuple[pd.DataFrame, pd.Series]:
    """Raw file.csv frame (strings) -> (adapted frame, original filename per row). Row order and every other column kept."""
    out = raw.copy()
    original = raw["filename"].copy()
    pairs = raw[["filename", "user"]].drop_duplicates()
    lut = {(f, u): adapt_path(f, u, version) for f, u in pairs.itertuples(index=False)}
    out["filename"] = [lut[(f, u)] for f, u in zip(raw["filename"], raw["user"])]
    return out, original
