# path_adapter_v3 vs path_adapter_v1

`model.pt`, `scales.npz`, thresholds, `features.py`, `preprocessor.py`, `encoding.py` and `preprocessing_config.json` are unchanged.
Only the filename handed to the unchanged file preprocessing differs. Code: `cyberia/preprocess/path_adapter.py`,
tests: `tests/test_path_adapter_v3.py`.

## What the frozen file features read from a path
`features.add_path_features` reads exactly three things:
* the path shape: ROOT, FOLDER, or OWN_FOLDER (a folder named after the user);
* the extension, from the vocabulary doc, exe, jpg, pdf, txt, zip (anything else becomes the unknown id);
* whether this exact filename is new for the user.

Folder names, the drive letter and the readable name are not model inputs.

## Problems found in v1 (unified dataset, 520 file events)
| Problem | Rows | Effect on the model input |
|---|---|---|
| Network paths (`\\server\share\...`) left unchanged | 21 | path shape OTHER |
| Extensions with no mapping (cs, java, cpp, h, py, html, nupkg; also db, lnk, dwg, accdb) | 62 | extension unknown |
| `C:/...`, `\\?\C:\...`, quotes, repeated separators not normalised | 0 (in this data) | path shape OTHER |
| Case-sensitive identity (Windows paths are case-insensitive) | 0 (in this data) | the same file counted as two different files |
| No file-type or folder category; unreadable surrogate names | all | reports only |

## v3 changes
1. **Normalisation:** separators, the `\\?\` and `\\.\` prefixes, quotes, repeated separators, and the drive letter. The surrogate hash is computed on the case-folded path.
2. **Network shares:** one folder level, giving shape FOLDER.
3. **File category for reports:** DOCUMENT, SPREADSHEET, PRESENTATION, PDF, TEXT, WEB, SOURCE_CODE, SCRIPT, IMAGE, ARCHIVE, PACKAGE, EXECUTABLE, DATABASE, SHORTCUT, CAD, AUDIO, VIDEO, DISK_IMAGE, CREDENTIAL, EMAIL, MAILBOX, TEMPORARY, NONE, UNKNOWN.
4. **Model extension by file format, only where the format matches:**
   - text formats (source code, html) become txt;
   - zip containers (nupkg and similar) become zip;
   - emails become doc;
   - DATABASE, SHORTCUT, CAD, media, disk images, credentials and mailboxes stay unknown, because CERT has no counterpart.

   Every mapping v1 had is kept.
5. **Folder category for reports:** OWN_PROFILE_{DESKTOP, DOCUMENTS, DOWNLOADS, ONEDRIVE, APPDATA, TEMP, ...}, OTHER_USER_PROFILE, PUBLIC_PROFILE, NETWORK_SHARE, PROGRAM_FILES, WINDOWS(_TEMP), PROGRAMDATA, TEMP, RECYCLE_BIN, DRIVE_ROOT, OWN_FOLDER, OTHER_FOLDER.
6. **Readable surrogate:** `<name>_<original ext>_<12-hex hash>.<model ext>`, for example `C:\USER\Q4_budget_xlsx_AA0C9E77C850.doc`.

   The hash is still needed. In the unified data, 173 of 389 distinct paths share a file name with another path of the same employee, for example `C:\Projects\Phoenix\BOM_Master.xlsx` and `...\AppData\Local\Temp\exfil\BOM_Master.xlsx`. With bare names, the staging copy would look already seen.
7. **Reports** keep the real path (`file`), and add `model_input_path`, `original_ext`, `file_category` and `folder_category`. These fields are never model inputs.

The original extension cannot be given to the model as it is. `.docx` would become the unknown id, which is exactly what caused the false alerts that v1 removed. It is kept in `original_ext` and inside the surrogate name.

## Comparison on the same evaluation data
**Simulator** (all runs of `data/sim/experiments_path_adapter`; 220 runs, cert and windows profiles, 7,834 file events):
- The complete file-module model input built by `file.build` is identical for v1 and v3 in every event.
- One run (windows, S2, late, seed 7) was scored end to end with both: 621 tokens, maximum surprise difference 0.0, no alert flips.
- False positives and detection are therefore those of v1 (see `../path_adapter_v1/REPORT.md`). The simulator only produces 8 extensions, all already handled by v1, and no network paths, so it cannot show the v3 changes.

**CERT `file.csv`** (200,000 rows): every path is unchanged by v3.

**Unified dataset** (real collectors, the population and the LLM generator; labels used only for evaluation):
- 34 of 520 file events get a different model input, all SYNTH01: 21 network paths and 13 newly mapped extensions.

| | v1 | v3 |
|---|---|---|
| File alerts | 7 | 6 |
| File false alerts | 5 | 4 |
| False-alert rate on normal files | 2.3 % | 1.8 % |
| Harmful file actions alerted | 2 / 283 | 2 / 283 |
| File AUC (event risk) | 0.524 | 0.559 |
| All modules: true / false alerts | 96 / 200 | 97 / 199 |
| All modules: AUC | 0.665 | 0.667 |

The 34 changed events:
- **21 normal network-share events:** median surprise 4.24 → 3.28; alerts 2 → 1.
- **11 normal events with a newly mapped extension:** median surprise 4.51 → 3.87; no alerts either way.
- **2 malicious events with a newly mapped extension:** SYNTH01 opening `payment_processor.cpp` and `encryption_keys.h` during an IP-theft scenario. Median surprise 4.41 → 1.62; not alerted by either version. Their v1 surprise came from the unreadable extension, not from the behaviour.

**Conclusion:** v3 is never worse than v1 on any evaluation set. It is slightly better on the real and generated data: one false alert fewer, file AUC +0.035. It handles more real Windows paths and gives investigators file and folder categories. The differences rest on few events and should not be read as a detection improvement. Detecting harmful file actions remains a model limitation (problem 3). v3 is the pipeline default (`pipeline.DEFAULT_PATH_ADAPTER`). v1 is still available with `--path-adapter path_adapter_v1`.
