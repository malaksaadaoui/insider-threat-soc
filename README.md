# Multimodal Android Malware Detection — CIC-MalDroid2020

A multimodal deep-learning model that classifies Android apps into malware
categories using three complementary views of each app: **static tabular
features**, a **DEX-as-image** rendering, and an **API-call sequence**. All
three views are extracted from the same APK and keyed by the same app hash, so
they can be fused into a single true-multimodal classifier (not just
multi-view).

---

## 1. The dataset

- **Name:** Multimodal CIC-MalDroid2020
- **Source:** https://www.kaggle.com/datasets/haotienducanh/multimodal-cic-andmal2020
- **Author:** Hao Tien Duc Anh
- **License:** MIT (public)
- **Size:** ~1.49 GB uncompressed (1.26 GB zipped)
- **Location in this project:** `data/multimodal_cic_maldroid2020.zip`

The author's description (verbatim):

> multi-modalities data for Android malware classification, which includes:
> - Tabular: static features extracted from .APK files.
> - Image: RGB images extracted from .DEX files.
> - Sequence: strings that present api-call sequences.

Every modality is provided in **four splits** — `train`, `test`, `adv`
(adversarial), and `obfus` (obfuscation) — so you can measure both accuracy and
robustness under attack / obfuscation.

### 1.1 The three modalities (verified from the actual files)

#### Tabular — static features — `Tabular/<split>-tabular.csv`
| File | Size |
|---|---|
| train-tabular.csv | 17.7 MB |
| test-tabular.csv | 7.6 MB |
| adv-tabular.csv | 8.0 MB |
| obfus-tabular.csv | 6.9 MB |

- **80 columns:** `apk_name` (the app hash — the join key) + **79 static
  features** such as `permission.CALL_PHONE`, `permission.INTERNET`,
  `permission.READ_EXTERNAL_STORAGE`, `permission.WRITE_SMS`, … (permissions
  and API-call indicators).
- One row per app.

#### Sequence — API-call sequences — `Sequence/<split>-sequence.json`
| File | Size |
|---|---|
| train-sequence.json | 145 MB |
| test-sequence.json | 62 MB |
| adv-sequence.json | 55 MB |
| obfus-sequence.json | 65 MB |

- Each JSON contains `GMLnames` (index → app hash) plus the API-call sequence
  per app.
- The sequence is an ordered string of API calls the app makes.

#### Image — DEX as RGB — `Image/<split>/<class>/<hash>.png`
- **26,078 PNG images.**
- The DEX (Dalvik bytecode) of each app rendered as an RGB image.
- Organized by split and class (verified example: `Image/adv/adware/<hash>.png`).

### 1.2 Labels — `hash_to_class.json` (and `class_to_hash.json`)
Maps each app hash to its malware class. **Five classes** (imbalanced):

| Class | Count |
|---|---|
| sms | 4,805 |
| benign | 4,030 |
| riskware | 3,892 |
| banking | 2,453 |
| adware | 1,511 |

~16,691 unique apps total. The image count (26,078) exceeds the app count
because apps appear across multiple splits.

### 1.3 How the modalities connect (the key to multimodality)
The join key across **all three modalities** is the **app hash**:

| Modality | Key field |
|---|---|
| Tabular CSV | `apk_name` |
| Image | the hash is the filename |
| Sequence JSON | `GMLnames` |
| `hash_to_class.json` | hash → label |

So for any one app you have its static features **and** its DEX image **and** its
API-call sequence, all linked by a single hash. This is the alignment that
makes a true multimodal model possible.

---

## 2. What the model does

Given an Android app, predict its category:

**adware / banking / riskware / sms / benign**

Inputs are the app's three views (tabular vector, DEX image, API-call sequence);
output is the class plus a confidence.

---

## 3. Architecture

```
app hash ─► Tabular CSV  ─► MLP / TabTransformer      ─► embedding ─┐
        ─► DEX PNG image ─► CNN (ResNet/EfficientNet)  ─► embedding ─┼► fusion ─► classifier ─► 5 classes
        ─► API-call seq  ─► tokenize + Transformer    ─► embedding ─┘
```

- **Static branch:** MLP / TabTransformer over the 79 tabular features.
- **Image branch:** CNN (e.g. ResNet / EfficientNet) over the RGB DEX image.
- **Sequence branch:** tokenize the API-call string → Transformer / 1D-CNN.
- **Fusion:** concatenate the three embeddings (optionally an attention layer
  to weight modalities) → classifier head.

---

## 4. Build plan (incremental — add modalities later)

A well-designed multimodal model is modular, so each modality can be built and
validated on its own and bolted on afterwards:

1. **Static branch first** — load the tabular CSVs, build an MLP/TabTransformer,
   train a single-modality baseline, set up the evaluation harness.
2. **Add the image branch** — CNN on the DEX images, fuse with the static
   embedding, measure the gain.
3. **Add the sequence branch** — sequence encoder, fuse all three.
4. **Robustness evaluation** — test on the `adv` and `obfus` splits.

Design the fusion to tolerate a missing modality (an availability flag per
modality + modality dropout during training). That lets each modality be
pretrained independently and added later without retraining everything from
scratch.

---

## 5. Training considerations

- **Class imbalance** (sms 4,805 vs adware 1,511): use class-weighted
  cross-entropy or focal loss. Report **macro-F1**, not accuracy (accuracy is
  misleading under imbalance).
- Use the provided **train/test** split for the main result; reserve
  **adv/obfus** for robustness.
- Report per-class precision/recall and a confusion matrix.

---

## 6. Project structure

```
multimodal/
├── README.md                       this file
├── data/                            dataset (zip + extracted)
│   └── multimodal_cic_maldroid2020.zip
├── src/                             model code (loaders, branches, fusion, train)
├── notebooks/                       Kaggle / experiment notebooks
└── models/                          saved weights
```

---

## 7. Getting the data ready

Extract the zip into `data/`:

```powershell
Expand-Archive -Path "data\multimodal_cic_maldroid2020.zip" -DestinationPath "data\" -Force
```

This produces:

```
data/
├── Image/        26,078 PNGs
├── Tabular/       4 CSVs
├── Sequence/      4 JSONs
├── hash_to_class.json
└── class_to_hash.json
```

(Left zipped by default to avoid creating 26k+ files; extract when you start
training.)

---

## 8. Running on Kaggle

The project is designed to run on Kaggle. Upload the dataset (zipped or
extracted) as a Kaggle dataset, point the loaders at
`/kaggle/input/<dataset-slug>/`, and run the training notebooks from
`notebooks/`.

---

## 9. Status

- [x] Dataset downloaded and verified (3 modalities, paired by hash, 5 classes, 4 splits)
- [ ] Data loaders (join three modalities on the app hash)
- [ ] Static (tabular) baseline model
- [ ] Image branch
- [ ] Sequence branch
- [ ] Fusion + final multimodal model
- [ ] Robustness evaluation (adv / obfus)
