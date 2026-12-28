# Installation Guide

## Prerequisites

- Python 3.10 or later
- pip
- Google Chrome (for the browser extension)

## 1. Install local dependencies

```bash
pip install -r requirements.txt
```

This installs the inference engine, API backend, and dashboard. It does **not** include GPU-accelerated training — that runs on Kaggle.

## 2. Training on Kaggle

### 2.1 Upload notebooks
Upload `01_early_fusion.ipynb` and `02_late_fusion.ipynb` to Kaggle as a new notebook.

### 2.2 Add the dataset
In the notebook editor, click **+ Add Data** and search for `nguyenquocvuongit/phish360`. Add it.

### 2.3 Enable GPU
Go to **Settings → Accelerator → GPU T4 x2** (or T4).

### 2.4 Run in order
Run `01_early_fusion.ipynb` first. It saves artefacts to `/kaggle/working/`.

Then run `02_late_fusion.ipynb`. It loads the scaler and preprocessing config saved by notebook 1.

### 2.5 Download artefacts
After both notebooks finish, download these files from `/kaggle/working/`:
- `early_fusion_best.pth`
- `text_model_best.pth`
- `image_model_best.pth`
- `metadata_model_best.pth`
- `preprocessing_config.json`
- `metadata_scaler.pkl`
- `thresholds.json`
- `calibration_ef.json`
- `calibration_lf.json`
- `fusion_weights.json`

Place them in `models/checkpoints/`.

## 3. Start the API backend

```bash
python -m src.api
```

The backend starts at `http://127.0.0.1:8000`.
API documentation is available at `http://127.0.0.1:8000/docs`.

## 4. Start the dashboard

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501`.

## 5. Install the browser extension

1. Open Chrome and go to `chrome://extensions/`.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked**.
4. Select the `extension/` folder.

The Phish360 icon appears in the toolbar. Click it to open the popup.

> **Note:** The extension communicates only with `http://127.0.0.1:8000`. No data is sent anywhere else.

## 6. Run tests

```bash
pytest tests/ -v
```
