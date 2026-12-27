# Fix 1 – file path adapter (experimental, opt-in) – 2026-12-04

Code: `cyberia/preprocess/path_adapter.py` (versions `path_adapter_v1`, `path_adapter_v2`), option `path_adapter=` in
`cyberia/preprocess/file.py: build` and `fusion.build_all`, `--path-adapter` in `cyberia.experiments.compare`.
Default = original preprocessing (no adapter). Not changed: `features.py`, `preprocessor.py`, `encoding.py`,
`preprocessing_config.json`, `model.pt`, `scales.npz`, thresholds (hash test passes).

## What the adapter does
Rewrites only the `filename` column given to the unchanged preprocessing, into a CERT-shaped surrogate:
* shape: drive root -> `X:\<id>.<ext>` (ROOT); under `\Users\<employee>\` -> `C:\<USER>\<id>.<ext>` (OWN_FOLDER, v1 only;
  v2 -> FOLDER); any other folder at any depth -> `X:\FOLDER\<id>.<ext>` (FOLDER).
* extension: fixed format-family table onto the training vocabulary (docx/xlsx/pptx -> doc, png -> jpg, 7z -> zip,
  msi/ps1 -> exe, log/csv -> txt, ...); no family -> kept, stays unknown.
* `<id>` = hash of the full original path: one-to-one, so `is_new_path_for_user` is identical (tested).
* CERT paths are unchanged (200,000 rows of CERT file.csv tested; all metrics on the cert profile identical).
* Reports keep the real path (`filename`); the surrogate is in `adapted_filename`.
No parameter was fitted on scores or labels.

## Results (windows-shaped paths, original model and scale; dev seeds 1–5 / held-out seeds 6–10, early + late attacks)
| | original preprocessing | v1 | v2 | reference: CERT-shaped paths |
|---|---|---|---|---|
| normal file surprise, median | 3.90 / 3.91 | 1.50 / 1.45 | 1.42 / 1.42 | 1.48 / 1.45 |
| FPR, normal file events | 3.6 % / 3.4 % | **1.5 % / 1.4 %** | 2.4 % / 1.5 % | 1.1 % / 2.1 % |
| file ROC (action) | 0.39 / 0.34 | 0.40 / 0.38 | 0.45 / 0.40 | 0.51 / 0.45 |
| file PR-AUC (base 0.224 / 0.266) | 0.191 / 0.206 | 0.185 / 0.211 | 0.203 / 0.221 | 0.249 / 0.235 (base 0.243 / 0.273) |
| file recall at alert | 2.0 % / 1.6 % | 1.1 % / 1.1 % | 1.1 % / 1.1 % | 1.7 % / 1.0 % |
| FPR all event tokens | 6.6 % / 6.3 % | 6.6 % / 6.3 % | 6.6 % / 6.3 % | 6.3 % / 6.3 % |
| attacks with ≥ 1 alert on a malicious action | 48/50 / 49/50 | 49/50 / 49/50 | 49/50 / 49/50 | 47/50 / 49/50 |

Full 220-timeline comparison with v1: `results.json`, `summary.csv` (cert profile identical to `../main`);
seed split: `seed_split.json`, `seed_split_v2.json`.

## Conclusions
1. The input incompatibility is fixed: with either version live paths score like CERT paths, and false alerts on normal
   file events fall by ~60 % (v1) on both seed halves.
2. File-attack detection is NOT improved and cannot be by a path fix: even on CERT-shaped paths the model ranks malicious
   file actions at chance or below (ROC 0.45–0.51, PR-AUC below base rate). The earlier "detections" of file attacks with
   nested paths came from every unreadable path scoring ~3.9. This belongs to fix 3.
3. Overall alert volume barely changes (file events are a small share of tokens).
4. v1 vs v2: v2 ranks file attacks slightly better (ROC +0.05 / +0.02) but has more file false alerts on the dev seeds
   (2.4 % vs 1.5 %); PR-AUC of both stays below the base rate. No clear winner; the differences are small for ~350–380
   malicious file tokens per half. v1 is kept as the recommended version (OWN_FOLDER is the closest equivalent of the
   training category, fewer false alerts); v2 stays available for comparison.

Synthetic results do not prove real-world performance.

## Commands (PowerShell)
```
python -m pytest tests\test_cyberia_path_adapter.py tests\test_protected_artifacts.py -q
python -m cyberia.experiments.compare --seeds 1-10 --path-adapter path_adapter_v1 --work data\sim\experiments_path_adapter --out reports\experiments\path_adapter_v1
```
