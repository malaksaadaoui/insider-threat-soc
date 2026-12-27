"""Experimental, versioned file-path adapter (fix 1: nested Windows paths).

The frozen file preprocessing (notebooks/file/features.py, NOT changed) only parses `X:\\file` and `X:\\DIR\\file`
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
# v3: v1 + path normalisation (/, \\?\ prefix, quotes, repeated separators, case-insensitive identity), network shares
# (UNC) as FOLDER, a file-type and folder category for reports, more extensions mapped by file format, readable
# surrogate names. Model input identical to v1 wherever v1 already produced a known shape and extension. See below.
VERSIONS = ("path_adapter_v1", "path_adapter_v2", "path_adapter_v3")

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
    if version == "path_adapter_v3":
        return _adapt_v3(path, user)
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


# ======================================================================================================================
# path_adapter_v3
#
# What the frozen features read from a filename (features.add_path_features, unchanged): the path shape (ROOT / FOLDER /
# OWN_FOLDER = folder named after the user), the extension (vocabulary doc, exe, jpg, pdf, txt, zip; anything else is the
# unknown id) and whether the exact filename is new for the user. Folder names, drive letter and the readable name are
# NOT model inputs. Hence:
# * the model input must keep one of the 6 extensions (an original ".docx" would be the unknown id again, the cause of
#   the false alerts fixed by v1); the ORIGINAL extension is kept in `describe()` and inside the readable name;
# * a full-path hash stays necessary: many real paths share a file name with another path of the same employee (e.g. a
#   staging copy in Temp\exfil), so the bare name would mark a first-time path as already seen;
# * the file-type and folder categories are for investigation / reports; they cannot change a score.
# ======================================================================================================================

# file-type category by format, and the training-vocabulary extension used for the model input (None = no CERT
# counterpart: stays the unknown id, never guessed). Everything v1 mapped keeps v1's model extension.
FILE_TYPES = {
    "DOCUMENT": (("doc", "docx", "docm", "dot", "dotx", "dotm", "odt", "rtf", "wpd", "pages"), "doc"),
    "SPREADSHEET": (("xls", "xlsx", "xlsm", "xlsb", "xlt", "xltx", "ods", "numbers", "csv"), "doc"),   # csv -> txt (v1)
    "PRESENTATION": (("ppt", "pptx", "pptm", "pps", "ppsx", "pot", "potx", "odp", "key"), "doc"),
    "EMAIL": (("eml", "msg"), "doc"),
    "PDF": (("pdf",), "pdf"),
    "TEXT": (("txt", "log", "md", "ini", "cfg", "conf", "json", "xml", "yaml", "yml", "tsv"), "txt"),
    "WEB": (("html", "htm", "css", "xhtml"), "txt"),
    "SOURCE_CODE": (("c", "h", "cpp", "hpp", "cc", "cs", "java", "go", "rs", "ts", "kt", "swift", "rb", "php", "sql", "r",
                     "ipynb", "scala", "m"), "txt"),
    "IMAGE": (("jpg", "jpeg", "png", "gif", "bmp", "tif", "tiff", "webp", "heic", "svg", "ico"), "jpg"),
    "ARCHIVE": (("zip", "7z", "rar", "tar", "gz", "tgz", "bz2", "xz", "cab"), "zip"),
    "PACKAGE": (("nupkg", "whl", "apk", "vsix", "appx", "msix", "crx"), "zip"),          # zip containers
    "EXECUTABLE": (("exe", "msi", "com", "scr", "dll", "sys", "jar", "cpl"), "exe"),
    "SCRIPT": (("bat", "cmd", "ps1", "psm1", "vbs", "js", "py", "sh", "hta", "wsf"), "exe"),
    # no counterpart among the 6 training extensions: category only, model sees the unknown id (as before)
    "DATABASE": (("db", "sqlite", "sqlite3", "mdb", "accdb", "dbf"), None),
    "SHORTCUT": (("lnk", "url"), None),
    "CAD": (("dwg", "dxf", "step", "stp", "stl", "igs"), None),
    "AUDIO": (("mp3", "wav", "flac", "m4a", "aac", "ogg"), None),
    "VIDEO": (("mp4", "avi", "mov", "mkv", "wmv", "webm"), None),
    "DISK_IMAGE": (("iso", "img", "vhd", "vhdx", "vmdk"), None),
    "CREDENTIAL": (("pem", "pfx", "p12", "cer", "crt", "kdbx", "ppk"), None),
    "MAILBOX": (("pst", "ost"), None),
    "TEMPORARY": (("tmp", "temp", "part", "crdownload"), None),
}
EXT_CATEGORY = {e: c for c, (exts, _) in FILE_TYPES.items() for e in exts}
EXT_MODEL_V3 = {e: m for _, (exts, m) in FILE_TYPES.items() for e in exts if m}
EXT_MODEL_V3.update(EXT_FAMILY)                     # v1's mapping wins where both exist (unchanged model input)

SHARED_PROFILES = {"PUBLIC", "DEFAULT", "DEFAULT USER", "ALL USERS"}
PROFILE_SUBFOLDERS = {"DESKTOP": "DESKTOP", "DOCUMENTS": "DOCUMENTS", "MY DOCUMENTS": "DOCUMENTS", "DOWNLOADS": "DOWNLOADS",
                      "PICTURES": "PICTURES", "VIDEOS": "VIDEOS", "MUSIC": "MUSIC", "ONEDRIVE": "ONEDRIVE"}
UNC_RX = re.compile(r"^\\\\(?P<server>[^\\]+)\\(?P<share>[^\\]+)(?:\\(?P<rest>.*))?$")


def normalise(path: str) -> str:
    """Windows path normalisation that never changes WHICH file is meant: quotes / surrounding spaces removed,
    '/' -> '\\', the \\\\?\\ and \\\\.\\ prefixes removed (\\\\?\\UNC\\ -> \\\\), repeated separators collapsed, drive letter upper
    case, trailing separator removed. Case of the rest is kept (shown in reports); identity is case-insensitive."""
    p = path.strip().strip('"').strip("'").strip().replace("/", "\\")
    low = p.lower()
    if low.startswith("\\\\?\\unc\\"):
        p = "\\\\" + p[8:]
    elif low.startswith("\\\\?\\") or low.startswith("\\\\.\\"):
        p = p[4:]
    unc = p.startswith("\\\\")
    p = re.sub(r"\\{2,}", r"\\", p.lstrip("\\"))
    p = ("\\\\" + p) if unc else p
    if re.match(r"^[A-Za-z]:", p):
        p = p[0].upper() + p[1:]
    if len(p) > 3 and p.endswith("\\"):
        p = p.rstrip("\\")
    return p


def _readable_token(path: str, base: str, ext: str | None) -> str:
    """Readable, collision-safe surrogate stem: <name>_<orig ext>_<hash of the case-folded normalised path>."""
    stem = base[: -(len(ext) + 1)] if ext else base
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:40] or "file"
    h = hashlib.sha1(path.lower().encode("utf-8")).hexdigest()[:12].upper()
    return f"{stem}_{ext}_{h}" if ext else f"{stem}_{h}"


def describe(path: str, user: str) -> dict:
    """Investigation attributes of the ORIGINAL path (not model inputs)."""
    p = normalise(path) if path else ""
    if not p or p == "<MISSING>":
        return {"normalised_path": p, "original_ext": None, "file_category": "NONE", "folder_category": "NONE"}
    base = re.split(r"\\", p)[-1]
    ext = _ext(base)
    fcat = "NONE" if not ext else EXT_CATEGORY.get(ext, "UNKNOWN")
    return {"normalised_path": p, "original_ext": ext, "file_category": fcat, "folder_category": _folder_category(p, user)}


def _folder_category(p: str, user: str) -> str:
    u = (user or "").strip().upper()
    m = UNC_RX.match(p)
    if m:
        return "NETWORK_SHARE"
    d = DRIVE_RX.match(p)
    if not d:
        return "OTHER"
    dirs = [x.upper() for x in d.group("rest").split("\\") if x][:-1]
    if not dirs:
        return "DRIVE_ROOT"
    if dirs[0] == u and len(dirs) == 1:
        return "OWN_FOLDER"                                  # CERT style: folder named after the employee
    if dirs[0] in ("USERS", "DOCUMENTS AND SETTINGS") and len(dirs) >= 2:
        who = dirs[1]
        if who in SHARED_PROFILES:
            return "PUBLIC_PROFILE"
        if who != u:
            return "OTHER_USER_PROFILE"
        rest = dirs[2:]
        if rest[:3] == ["APPDATA", "LOCAL", "TEMP"]:
            return "OWN_PROFILE_TEMP"
        if rest[:1] == ["APPDATA"]:
            return "OWN_PROFILE_APPDATA"
        sub = PROFILE_SUBFOLDERS.get(rest[0]) if rest else None
        if rest and rest[0].startswith("ONEDRIVE"):
            sub = "ONEDRIVE"
        return f"OWN_PROFILE_{sub}" if sub else "OWN_PROFILE"
    if dirs[0] in ("PROGRAM FILES", "PROGRAM FILES (X86)"):
        return "PROGRAM_FILES"
    if dirs[0] == "WINDOWS":
        return "WINDOWS_TEMP" if dirs[1:2] == ["TEMP"] else "WINDOWS"
    if dirs[0] == "PROGRAMDATA":
        return "PROGRAMDATA"
    if dirs[0] in ("TEMP", "TMP"):
        return "TEMP"
    if dirs[0] == "$RECYCLE.BIN":
        return "RECYCLE_BIN"
    return "OTHER_FOLDER"


def _adapt_v3(path: str, user: str) -> str:
    raw = path.strip()
    if not raw or raw == "<MISSING>":
        return path
    p = normalise(raw)
    u = (user or "").strip().upper()
    o = ORIGINAL_RX.match(p)
    if o:                                                    # shape already understood (CERT paths): as v1
        ext = _ext(o.group("base"))
        fam = EXT_MODEL_V3.get(ext) if ext else None
        if fam is None or fam == ext:
            return path if p == raw else p                   # CERT vocabulary / no counterpart: unchanged
        return f"{p[: o.start('base')]}{_readable_token(p, o.group('base'), ext)}.{fam}"
    unc = UNC_RX.match(p)
    if unc:                                                  # network share: one folder level, drive letter is not read
        parts = [x for x in (unc.group("rest") or "").split("\\") if x]
        if not parts:
            return path
        drive, dirs, base = "N", ["SHARE"], parts[-1]
    else:
        m = DRIVE_RX.match(p)
        if not m:
            return path                                      # relative / unknown form: not guessed, stays OTHER
        parts = [x for x in m.group("rest").split("\\") if x]
        if not parts:
            return path
        drive, dirs, base = m.group("drive").upper(), parts[:-1], parts[-1]
    ext = _ext(base)
    fam = EXT_MODEL_V3.get(ext, ext) if ext else None
    name = _readable_token(p, base, ext) + (f".{fam}" if fam else "")
    low = [x.upper() for x in dirs]
    if not unc and len(low) >= 2 and low[0] in ("USERS", "DOCUMENTS AND SETTINGS") and low[1] == u:
        return f"C:\\{u}\\{name}"                            # inside the employee's own profile -> OWN_FOLDER
    if not dirs:
        return f"{drive}:\\{name}"                           # drive root -> ROOT
    folder = _folder_category(p, u)                          # readable folder name; any name != user -> FOLDER
    folder = re.sub(r"[^A-Z0-9_]", "_", folder)
    if folder == u:
        folder = "FOLDER" if u != "FOLDER" else "DIR"
    return f"{drive}:\\{folder}\\{name}"
