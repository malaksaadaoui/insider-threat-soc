# %% [markdown]
# # Multimodal Android Malware Detection: Early Fusion vs Late Fusion
#
# ## Goal
# This notebook trains and compares TWO fusion strategies on the same dataset:
#
# **Early Fusion**
# - Flatten all three modalities into one big vector BEFORE any learning
# - Feed that single vector into one MLP
# - Simple, fast, no deep encoders
#
# **Late Fusion**
# - Train three separate deep models (one per modality)
# - Each model makes its own prediction independently
# - Combine the three predictions at the END using learned weights
# - More complex, slower, but each modality gets a specialized encoder
#
# ## The three modalities
#
# | Modality | What it is | Early fusion representation | Late fusion encoder |
# |---|---|---|---|
# | Tabular | 400 static app features (permissions, APIs) | 400-dim vector (used directly) | MLP |
# | Image | DEX bytecode rendered as RGB PNG | 9 image statistics (mean/std/entropy per channel) | EfficientNet-B0 CNN |
# | Sequence | Ordered API calls during sandbox execution | 500-dim bag-of-words frequency vector | 2-layer Transformer |
#
# ## Expected output files (saved to /kaggle/working/)
# - early_fusion.pt — trained early fusion model weights
# - late_fusion.pt — trained late fusion model weights
# - fusion_comparison_results.json — all metrics side by side
# - fusion_comparison_confusion.png — confusion matrices for both models
# - fusion_comparison_training_curve.png — training curves for both models
#
# ## How to run
# 1. Attach dataset haotienducanh/multimodal-cic-andmal2020 as input
# 2. Set Accelerator to GPU T4 x2 in Settings
# 3. Restart kernel, then Run All
# 4. Set QUICK_TEST = True for a fast 2-epoch smoke run first

# %% Setup
# ============================================================
# Import all required libraries
# ============================================================
import os, json, random, time, warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
# If CUDA is False: go to Settings -> Accelerator -> GPU T4 x2 -> Save -> Restart & Run All

@dataclass
class Config:
    SEED: int = 42

    # Set to True for a 2-epoch smoke run on a small subsample
    # to verify everything works before the full run
    QUICK_TEST: bool = False

    # --- Shared training settings ---
    VAL_RATIO: float = 0.1    # 10% of train data used for validation
    PATIENCE: int = 5         # stop if no improvement for this many epochs
    WEIGHT_DECAY: float = 1e-4
    FOCAL_GAMMA: float = 2.0  # focal loss focusing parameter
    DROPOUT: float = 0.3
    NUM_CLASSES: int = 5

    # --- Early fusion specific ---
    EF_BATCH_SIZE: int = 256  # MLP can handle large batches
    EF_EPOCHS: int = 50       # MLP trains fast, more epochs is fine
    EF_LR: float = 1e-3
    BOW_SIZE: int = 500       # top-500 API tokens for bag-of-words
    IMG_STATS_DIM: int = 9    # 3 channels x 3 stats (mean, std, entropy)

    # --- Late fusion specific ---
    LF_BATCH_SIZE: int = 32   # CNN needs smaller batches due to memory
    LF_EPOCHS_BRANCH: int = 10  # epochs per branch (static/image/sequence)
    LF_EPOCHS_STATIC: int = 25  # static MLP trains faster, more epochs
    LF_EPOCHS_FUSION: int = 10  # epochs for the fusion weight training
    LF_LR_HEAD: float = 1e-3
    LF_LR_BACKBONE: float = 1e-4  # lower LR for pretrained EfficientNet
    EMBED_DIM: int = 128      # embedding size output by each branch
    MAX_SEQ_LEN: int = 512    # truncate/pad sequences to this length
    MAX_VOCAB: int = 10000    # transformer vocabulary size

cfg = Config()
if cfg.QUICK_TEST:
    cfg.EF_EPOCHS = 2
    cfg.LF_EPOCHS_BRANCH = 2
    cfg.LF_EPOCHS_STATIC = 2
    cfg.LF_EPOCHS_FUSION = 2

def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

set_seed(cfg.SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
print("Device:", device)

# --- Find dataset path ---
# Kaggle mounts datasets under /kaggle/input/ but the exact subfolder
# depends on how the dataset was uploaded. We try common variants.
CANDIDATES = [
    "/kaggle/input/datasets/haotienducanh/multimodal-cic-andmal2020",
    "/kaggle/input/multimodal-cic-andmal2020",
    "/kaggle/input/haotienducanh/multimodal-cic-andmal2020",
    "data", "../data",
]
BASE_DIR = next((p for p in CANDIDATES if os.path.isdir(os.path.join(p, "Tabular"))), None)
if BASE_DIR is None and os.path.isdir("/kaggle/input"):
    import glob
    hits = glob.glob("/kaggle/input/**/Tabular", recursive=True)
    if hits:
        BASE_DIR = os.path.dirname(sorted(hits)[0])
assert BASE_DIR is not None, (
    "Dataset not found.\n"
    "On Kaggle: attach haotienducanh/multimodal-cic-andmal2020 as input,\n"
    "then Restart & Run All.")

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
print("Dataset:", BASE_DIR)
print("Outputs:", OUT_DIR)

CLASS_NAMES = ["adware", "banking", "benign", "riskware", "sms"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

# %% Data loading
# ============================================================
# Load all three modalities from disk.
# Every sample is identified by its app hash (SHA256).
# The hash is the join key across all three modalities.
# ============================================================

def load_labels():
    """
    Load ground-truth labels.
    File: hash_to_class.json
    Format: {"hash": "classname", ...}
    Returns: {hash: class_index (0-4)}
    """
    with open(os.path.join(BASE_DIR, "hash_to_class.json")) as fh:
        raw = json.load(fh)
    return {h: CLASS_TO_IDX[c] for h, c in raw.items() if c in CLASS_TO_IDX}

def load_tabular(split):
    """
    Load static analysis features.
    File: Tabular/<split>-tabular.csv
    - 400 columns: permission flags, API presence indicators, etc.
    - 1 identifier column (apk_name = hash)
    - 1 label column (Class, dropped — we use hash_to_class.json)
    Returns: {hash: np.array(400,)}, feature_dimension
    """
    df = pd.read_csv(os.path.join(BASE_DIR, "Tabular", split + "-tabular.csv"))
    drop_cols = ["apk_name"] + (["Class"] if "Class" in df.columns else [])
    feats = df.drop(columns=drop_cols).fillna(0.0).astype("float32")
    hashes = [str(h) for h in df["apk_name"].tolist()]
    return dict(zip(hashes, feats.to_numpy())), feats.shape[1]

def load_sequences(split):
    """
    Load API-call sequences.
    File: Sequence/<split>-sequence.json
    Structure:
      GMLnames: {index: hash}   <- maps position to app hash
      Label:    {index: string} <- the actual sequence string
    Each sequence is space-separated API method names, e.g.:
      "onCreate startActivity getDeviceId connect sendto"
    Returns: {hash: "sequence string"}
    """
    with open(os.path.join(BASE_DIR, "Sequence", split + "-sequence.json")) as fh:
        obj = json.load(fh)
    gml = obj.get("GMLnames", {})
    lab = obj.get("Label", {})
    return {
        str(gml[i]): lab[i]
        for i in gml
        if i in lab and isinstance(lab[i], str) and lab[i].strip()
    }

def load_image_index(split):
    """
    Build hash -> image path index (images are loaded on demand, not into RAM).
    Directory structure: Image/<split>/<classname>/<hash>.png
    Returns: {hash: "/full/path/to/image.png"}
    """
    index = {}
    base = os.path.join(BASE_DIR, "Image", split)
    if not os.path.isdir(base): return index
    for cls in os.listdir(base):
        d = os.path.join(base, cls)
        if not os.path.isdir(d): continue
        for fn in os.listdir(d):
            if fn.endswith(".png"): index[fn[:-4]] = os.path.join(d, fn)
    return index

print("\nLoading all splits...")
LABELS = load_labels()
SPLITS = {}
FEAT_DIM = None

for split in ["train", "test", "adv", "obfus"]:
    tab, fd = load_tabular(split)
    seq = load_sequences(split)
    img = load_image_index(split)
    if FEAT_DIM is None: FEAT_DIM = fd
    hashes = (set(tab) | set(seq) | set(img)) & set(LABELS)
    samples = [
        {"hash": h, "label": LABELS[h],
         "tabular": tab.get(h), "sequence": seq.get(h), "image": img.get(h)}
        for h in hashes
    ]
    SPLITS[split] = samples
    print("  %s: %d apps | tab=%d | seq=%d | img=%d" % (
        split, len(samples),
        sum(s["tabular"] is not None for s in samples),
        sum(s["sequence"] is not None for s in samples),
        sum(s["image"] is not None for s in samples)))
print("Feature dimension:", FEAT_DIM)

# %% Leakage check and train/val split
# ============================================================
# Data leakage: if the same app appears in both train and test,
# the model memorises it and results are artificially inflated.
# We verify this never happens before any training.
# ============================================================

print("\nLeakage check...")
tr_h = set(s["hash"] for s in SPLITS["train"])
te_h = set(s["hash"] for s in SPLITS["test"])
assert not (tr_h & te_h), "LEAKAGE: train/test overlap!"
print("  train ∩ test = 0  ✓")
ROB_VALID = True
for other in ["adv", "obfus"]:
    oh = set(s["hash"] for s in SPLITS[other])
    if tr_h & oh:
        ROB_VALID = False
        print("  WARNING: train ∩ %s overlap — robustness results INVALID" % other)
    else:
        print("  train ∩ %s = 0  ✓" % other)
print("  Robustness evaluation valid:", ROB_VALID)

def stratified_split(samples, val_ratio, seed):
    """
    Split into train/val maintaining class proportions.
    Groups by class first so each class has val_ratio held out.
    """
    by_cls = defaultdict(list)
    for s in samples: by_cls[s["label"]].append(s)
    rng = random.Random(seed); tr, va = [], []
    for cls in sorted(by_cls):
        lst = list(by_cls[cls]); rng.shuffle(lst)
        k = max(1, int(len(lst) * val_ratio))
        va.extend(lst[:k]); tr.extend(lst[k:])
    return tr, va

train_samples, val_samples = stratified_split(SPLITS["train"], cfg.VAL_RATIO, cfg.SEED)

if cfg.QUICK_TEST:
    def sub(s, n):
        by_cls = defaultdict(list)
        for x in s: by_cls[x["label"]].append(x)
        rng = random.Random(42); out = []
        for c in sorted(by_cls):
            lst = list(by_cls[c]); rng.shuffle(lst); out.extend(lst[:n])
        return out
    train_samples = sub(train_samples, 100)
    val_samples   = sub(val_samples, 30)
    for k in ["test","adv","obfus"]: SPLITS[k] = sub(SPLITS[k], 50)
    print("QUICK_TEST: data subsampled")

cnt = Counter(s["label"] for s in train_samples)
total = sum(cnt.values())
print("\nClass distribution in training set:")
for i, name in enumerate(CLASS_NAMES):
    print("  %-10s %d" % (name, cnt.get(i, 0)))

# Class weights: rare classes get higher weight so the loss treats
# every class equally despite imbalance
class_weights = torch.tensor(
    [total / (cfg.NUM_CLASSES * cnt.get(i, 1)) for i in range(cfg.NUM_CLASSES)],
    dtype=torch.float32)
class_weights = class_weights / class_weights.mean()
print("\nClass weights (higher = rarer):")
for i, name in enumerate(CLASS_NAMES):
    print("  %-10s %.3f" % (name, class_weights[i].item()))

# %% Shared utilities
# ============================================================
# Loss function and training helpers used by BOTH models
# ============================================================

class FocalLoss(nn.Module):
    """
    Focal loss: focuses training on hard, misclassified examples.

    Formula: -(1 - p_correct)^gamma * log(p_correct)

    When gamma=2:
    - Easy example (p_correct=0.9): weight = (1-0.9)^2 = 0.01  <- mostly ignored
    - Hard example (p_correct=0.2): weight = (1-0.2)^2 = 0.64  <- given more attention

    Combined with class_weights, rare malware families are not ignored.
    """
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        if weight is not None: self.register_buffer("w", weight)
        else: self.w = None

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()

criterion = FocalLoss(cfg.FOCAL_GAMMA, class_weights.to(device))

def to_dev(b):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}

def run_epoch(model, loader, opt=None, scaler=None):
    model.train(opt is not None)
    total, n = 0.0, 0
    for b in loader:
        b = to_dev(b)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(model(b), b["label"])
        if opt:
            opt.zero_grad(set_to_none=True)
            if use_amp and scaler:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
        total += loss.item(); n += 1
    return total / max(n, 1)

@torch.no_grad()
def predict(model, loader):
    model.eval(); ys, ps = [], []
    for b in loader:
        b = to_dev(b)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            ps.extend(model(b).argmax(1).tolist())
        ys.extend(b["label"].tolist())
    return np.array(ys), np.array(ps)

def report_metrics(ys, ps, title):
    """
    Compute and print evaluation metrics.

    Why macro-F1 and NOT accuracy?
    Accuracy is misleading with imbalanced classes.
    If 40% of test apps are sms, a dumb model that always predicts
    'sms' gets 40% accuracy but detects zero malware.
    Macro-F1 computes F1 per class then averages — every class counts equally.
    """
    mf1 = f1_score(ys, ps, average="macro")
    print("[%s] macro-F1 = %.4f" % (title, mf1))
    print(classification_report(ys, ps, target_names=CLASS_NAMES, digits=3, zero_division=0))
    return {"macro_f1": float(mf1),
            "confusion": confusion_matrix(ys, ps, labels=list(range(cfg.NUM_CLASSES))).tolist()}

def make_scaler():
    try: return torch.amp.GradScaler("cuda", enabled=use_amp)
    except: return torch.cuda.amp.GradScaler(enabled=use_amp)

RESULTS = {}  # all results go here, saved to JSON at the end

# ============================================================
# ============================================================
#
#                   PART 1: EARLY FUSION
#
# ============================================================
# ============================================================

# %% Early fusion — feature extraction
# ============================================================
# WHAT IS EARLY FUSION?
#
# We convert ALL modalities to numbers BEFORE any model sees them,
# then concatenate everything into ONE big vector.
#
# [tabular_400 | image_stats_9 | bow_500] = 909-dim vector
#                                           → one MLP → 5 classes
#
# The image is NOT loaded through a CNN — instead we extract 9
# simple statistics (mean, std, entropy per RGB channel).
# The sequence is NOT processed by a Transformer — instead we
# count how often each API token appears (bag-of-words).
#
# ADVANTAGE: fast to train, interpretable features
# DISADVANTAGE: loses image spatial structure and sequence ordering
# ============================================================

print("\n" + "="*60)
print("PART 1: EARLY FUSION")
print("="*60)
print("Building bag-of-words vocabulary from training sequences...")

def build_bow_vocab(sequences, max_size):
    """
    Count all API tokens in training sequences.
    Keep only the top max_size most frequent ones.
    Example: {"run": 0, "toString": 1, "init": 2, ...}
    """
    c = Counter()
    for s in sequences: c.update(s.split())
    return {tok: i for i, (tok, _) in enumerate(c.most_common(max_size))}

train_seqs = [s["sequence"] for s in train_samples if s["sequence"]]
BOW_VOCAB = build_bow_vocab(train_seqs, cfg.BOW_SIZE)
print("  Vocabulary: %d tokens | top 5: %s" % (len(BOW_VOCAB), list(BOW_VOCAB.keys())[:5]))

FUSION_DIM = FEAT_DIM + cfg.IMG_STATS_DIM + cfg.BOW_SIZE
print("  Early fusion input dim: %d (tab=%d + img=%d + bow=%d)" % (
    FUSION_DIM, FEAT_DIM, cfg.IMG_STATS_DIM, cfg.BOW_SIZE))

def extract_image_stats(image_path):
    """
    Extract 9 statistics from a DEX bytecode image (no CNN).
    For each of 3 RGB channels: mean, standard deviation, entropy.
    Mean   = average brightness of this channel
    Std    = how much variation exists (packed code has low std)
    Entropy= information content (random-looking = high entropy = possibly packed/encrypted)
    """
    if image_path is None:
        return np.zeros(cfg.IMG_STATS_DIM, dtype=np.float32)
    try:
        with Image.open(image_path) as im:
            arr = np.array(im.convert("RGB"), dtype=np.float32) / 255.0
        features = []
        for c in range(3):
            ch = arr[:, :, c].flatten()
            hist, _ = np.histogram(ch, bins=256, range=(0, 1))
            hist = hist / (hist.sum() + 1e-8)
            entropy = -np.sum(hist * np.log2(hist + 1e-8))
            features.extend([ch.mean(), ch.std(), entropy])
        return np.array(features, dtype=np.float32)
    except:
        return np.zeros(cfg.IMG_STATS_DIM, dtype=np.float32)

def extract_bow(sequence, vocab, size):
    """
    Count API token frequencies (bag-of-words).
    'run toString run init' -> [2, 1, 1, 0, ...] (normalized)
    ORDER IS LOST — just counts. The late fusion Transformer preserves order.
    """
    vec = np.zeros(size, dtype=np.float32)
    if sequence:
        for tok in sequence.split():
            if tok in vocab: vec[vocab[tok]] += 1.0
        s = vec.sum()
        if s > 0: vec /= s
    return vec

def build_fusion_vec(sample):
    tab = sample["tabular"].astype(np.float32) if sample["tabular"] is not None else np.zeros(FEAT_DIM, dtype=np.float32)
    img = extract_image_stats(sample["image"])
    bow = extract_bow(sample["sequence"], BOW_VOCAB, cfg.BOW_SIZE)
    return np.concatenate([tab, img, bow])

print("Pre-computing early fusion vectors...")
for split_name in ["train", "test", "adv", "obfus"]:
    t0 = time.time()
    for s in SPLITS[split_name]: s["ef_vec"] = build_fusion_vec(s)
    print("  %s done (%.0fs)" % (split_name, time.time()-t0))

# %% Early fusion — dataset, model, training
class EFDataset(Dataset):
    """Dataset returning pre-computed fusion vectors. No on-the-fly loading needed."""
    def __init__(self, samples):
        self.samples = samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        s = self.samples[i]
        return {"x": torch.from_numpy(s["ef_vec"]),
                "label": torch.tensor(s["label"], dtype=torch.long)}

def ef_loader(samples, training):
    return DataLoader(EFDataset(samples), batch_size=cfg.EF_BATCH_SIZE,
        shuffle=training, num_workers=2, pin_memory=True,
        drop_last=training and len(samples)>10)

class EarlyFusionMLP(nn.Module):
    """
    Single MLP classifier for early fusion.

    Takes the 909-dim concatenated vector and outputs 5 class logits.
    Architecture: 909 → 512 → 256 → 128 → 5
    Each hidden layer: Linear + BatchNorm + ReLU + Dropout

    BatchNorm: normalises activations, speeds up training
    Dropout: randomly zeros neurons — prevents overfitting
    """
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(cfg.DROPOUT),
            nn.Linear(512, 256),       nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(cfg.DROPOUT),
            nn.Linear(256, 128),       nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(cfg.DROPOUT),
            nn.Linear(128, cfg.NUM_CLASSES))
    def forward(self, b): return self.net(b["x"])

ef_model = EarlyFusionMLP(FUSION_DIM).to(device)
n_ef = sum(p.numel() for p in ef_model.parameters() if p.requires_grad)
print("\nEarly fusion MLP: {:,} parameters".format(n_ef))

ef_opt = torch.optim.AdamW(ef_model.parameters(), lr=cfg.EF_LR, weight_decay=cfg.WEIGHT_DECAY)
ef_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(ef_opt, mode="max", factor=0.5, patience=3)
ef_scaler = make_scaler()
ef_tr = ef_loader(train_samples, True)
ef_va = ef_loader(val_samples, False)

ef_best, ef_wait = -1.0, 0
ef_losses, ef_f1s = [], []
EF_PATH = os.path.join(OUT_DIR, "models", "early_fusion.pt")

print("\nTraining Early Fusion MLP...")
for ep in range(1, cfg.EF_EPOCHS+1):
    t0 = time.time()
    tl = run_epoch(ef_model, ef_tr, ef_opt, ef_scaler)
    ys, ps = predict(ef_model, ef_va)
    vf1 = f1_score(ys, ps, average="macro")
    ef_losses.append(tl); ef_f1s.append(vf1)
    print("EF epoch %3d/%d | loss=%.4f | val-F1=%.4f | %.0fs" % (ep, cfg.EF_EPOCHS, tl, vf1, time.time()-t0))
    ef_sched.step(vf1)
    if vf1 > ef_best:
        ef_best = vf1; ef_wait = 0
        torch.save(ef_model.state_dict(), EF_PATH)
        print("  → best saved")
    else:
        ef_wait += 1
        if ef_wait >= cfg.PATIENCE: print("Early stop"); break

ef_model.load_state_dict(torch.load(EF_PATH, map_location=device))
print("Early fusion best val macro-F1: %.4f" % ef_best)

# %% Early fusion — evaluation
print("\n--- Early Fusion Evaluation ---")
ys, ps = predict(ef_model, ef_loader(SPLITS["test"], False))
RESULTS["early_fusion_test"] = report_metrics(ys, ps, "Early Fusion @ test")

if ROB_VALID:
    for split in ["adv", "obfus"]:
        ys, ps = predict(ef_model, ef_loader(SPLITS[split], False))
        RESULTS["early_fusion_"+split] = report_metrics(ys, ps, "Early Fusion @ "+split)
        print("  Degradation vs test: %+.4f" % (RESULTS["early_fusion_"+split]["macro_f1"] - RESULTS["early_fusion_test"]["macro_f1"]))

# ============================================================
# ============================================================
#
#                   PART 2: LATE FUSION
#
# ============================================================
# ============================================================

# %% Late fusion — vocabulary and dataset
# ============================================================
# WHAT IS LATE FUSION?
#
# Each modality gets its OWN deep encoder trained separately:
# - Tabular (400 features) → MLP → 128-dim embedding → 5-class head
# - Image (256x256 RGB PNG) → EfficientNet-B0 CNN → 128-dim embedding → 5-class head
# - Sequence (API tokens) → Transformer → 128-dim embedding → 5-class head
#
# Each encoder is trained independently to convergence.
# Then we freeze all branch weights and train ONLY three scalar
# weights (one per branch) that control how much each branch's
# probability prediction contributes to the final answer.
#
# ADVANTAGE: each modality gets the right architecture for its data type
#   - CNN preserves spatial patterns in the image
#   - Transformer preserves order in the API call sequence
# DISADVANTAGE: 3x more training time, 3x more GPU memory
# ============================================================

print("\n" + "="*60)
print("PART 2: LATE FUSION")
print("="*60)
print("Building transformer vocabulary from training sequences...")

def build_transformer_vocab(seqs, max_size):
    """
    Build token vocabulary for the Transformer.
    <PAD> (index 0): padding token to make all sequences same length
    <UNK> (index 1): unknown token for API calls not seen in training
    """
    c = Counter()
    for s in seqs: c.update(s.split())
    v = {"<PAD>": 0, "<UNK>": 1}
    for tok, _ in c.most_common(max_size-2): v[tok] = len(v)
    return v

TR_VOCAB = build_transformer_vocab(train_seqs, cfg.MAX_VOCAB)
print("  Transformer vocab: %d tokens" % len(TR_VOCAB))

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
TRAIN_TF = T.Compose([
    T.RandomResizedCrop(224, scale=(0.85,1.0)),
    T.ColorJitter(0.05,0.05,0.05),
    T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
EVAL_TF = T.Compose([
    T.Resize(232), T.CenterCrop(224),
    T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

class LFDataset(Dataset):
    """
    Dataset for late fusion branches.
    Returns all three raw modalities so each branch encoder can process them.
    Images are loaded on-the-fly per batch (not all 11k into RAM at once).
    Sequences are tokenised using the transformer vocabulary.
    """
    def __init__(self, samples, training=False):
        self.samples = samples; self.training = training
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        s = self.samples[i]
        t  = torch.from_numpy(s["tabular"].astype(np.float32)) if s["tabular"] is not None else torch.zeros(FEAT_DIM)
        t_av = s["tabular"] is not None
        if s["image"]:
            try:
                with Image.open(s["image"]) as f:
                    im = (TRAIN_TF if self.training else EVAL_TF)(f.convert("RGB"))
                i_av = True
            except: im = torch.zeros(3,224,224); i_av = False
        else: im = torch.zeros(3,224,224); i_av = False
        if s["sequence"]:
            ids = [TR_VOCAB.get(tok,1) for tok in s["sequence"].split()[:cfg.MAX_SEQ_LEN]]
            ids = ids + [0]*(cfg.MAX_SEQ_LEN-len(ids))
            sq = torch.tensor(ids, dtype=torch.long); s_av = True
        else: sq = torch.zeros(cfg.MAX_SEQ_LEN, dtype=torch.long); s_av = False
        return {"tabular":t, "image":im, "sequence":sq,
                "label":torch.tensor(s["label"], dtype=torch.long),
                "t_av":torch.tensor(float(t_av)),
                "i_av":torch.tensor(float(i_av)),
                "s_av":torch.tensor(float(s_av))}

def lf_loader(samples, training):
    return DataLoader(LFDataset(samples, training), batch_size=cfg.LF_BATCH_SIZE,
        shuffle=training, num_workers=2, pin_memory=True,
        drop_last=training and len(samples)>10)

def avail(samples, key): return [s for s in samples if s[key] is not None]

# %% Late fusion — branch model definitions

class StaticBranch(nn.Module):
    """
    MLP encoder for the 400 static tabular features.
    400 → 256 (BatchNorm+ReLU+Dropout) → 128 embedding
    Availability flag: if tabular is missing, output is zeroed.
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEAT_DIM,256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(cfg.DROPOUT),
            nn.Linear(256,cfg.EMBED_DIM), nn.ReLU())
    def forward(self, x, av): return self.net(x) * av.unsqueeze(1)

class ImageBranch(nn.Module):
    """
    CNN encoder for the DEX bytecode image.
    Uses EfficientNet-B0 pretrained on ImageNet as a backbone.
    Why pretrained? Even though malware images look different from
    photos, the low-level feature detectors (edges, textures) transfer.
    The final linear layers are replaced and trained from scratch.
    1280-dim backbone output → 256 → 128 embedding
    """
    def __init__(self):
        super().__init__()
        from torchvision.models import efficientnet_b0
        try: m = efficientnet_b0(weights="IMAGENET1K_V1")
        except: m = efficientnet_b0()
        self.backbone = m.features
        self.proj = nn.Sequential(
            nn.Linear(1280,256), nn.ReLU(), nn.Dropout(cfg.DROPOUT),
            nn.Linear(256,cfg.EMBED_DIM))
    def forward(self, x, av):
        return self.proj(self.backbone(x).mean(dim=[2,3])) * av.unsqueeze(1)

class SequenceBranch(nn.Module):
    """
    Transformer encoder for the ordered API-call sequence.
    Why Transformer? It uses self-attention to learn which API calls
    are important in context — 'connect' after 'getDeviceId' is more
    suspicious than 'connect' alone.
    Token embedding (128-dim) + positional encoding → 2-layer Transformer
    → mean-pool over sequence → 128 embedding
    """
    def __init__(self, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, cfg.EMBED_DIM, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, cfg.MAX_SEQ_LEN, cfg.EMBED_DIM))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(cfg.EMBED_DIM,4,256,cfg.DROPOUT,batch_first=True,norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.proj = nn.Linear(cfg.EMBED_DIM, cfg.EMBED_DIM)
    def forward(self, ids, av):
        h = self.embed(ids) + self.pos[:,:ids.size(1)]
        h = self.encoder(h)
        mask = (ids!=0).unsqueeze(2).float()
        pooled = (h*mask).sum(1)/mask.sum(1).clamp(min=1.0)
        return F.relu(self.proj(pooled)) * av.unsqueeze(1)

def make_head():
    """Classification head shared by all three branches: 128 → 5 classes."""
    return nn.Sequential(
        nn.Linear(cfg.EMBED_DIM,128), nn.ReLU(), nn.Dropout(cfg.DROPOUT),
        nn.Linear(128, cfg.NUM_CLASSES))

class UnimodalModel(nn.Module):
    """Wraps one branch + head for standalone training."""
    def __init__(self, branch, modality):
        super().__init__()
        self.branch=branch; self.modality=modality; self.head=make_head()
    def forward(self, b):
        if self.modality=="tabular": e=self.branch(b["tabular"],b["t_av"]>0.5)
        elif self.modality=="image": e=self.branch(b["image"],b["i_av"]>0.5)
        else: e=self.branch(b["sequence"],b["s_av"]>0.5)
        return self.head(e)

class LateFusionModel(nn.Module):
    """
    Late fusion: combine three independently-trained branch predictions.

    Each branch outputs a probability vector over 5 classes.
    Three learned scalar weights (one per branch) determine how much
    each branch contributes. Weights are softmax-normalised so they
    always sum to 1.

    If a modality is missing (availability flag=False), its weight is
    zeroed and the remaining branches pick up the slack.

    Why only train the weights and not the branches?
    The branches are already trained to their best performance.
    Training them again together risks overfitting since the signal
    from just 3 scalars is very weak.
    """
    def __init__(self, static_m, image_m, seq_m):
        super().__init__()
        self.static=static_m; self.image=image_m; self.seq=seq_m
        # Three scalar weights, initialised equal (zeros before softmax = 1/3 each)
        self.log_weights = nn.Parameter(torch.zeros(3))
    def forward(self, b):
        with torch.no_grad():
            p_s = torch.softmax(self.static(b), dim=1)
            p_i = torch.softmax(self.image(b),  dim=1)
            p_q = torch.softmax(self.seq(b),    dim=1)
        t_av=(b["t_av"]>0.5).float().unsqueeze(1)
        i_av=(b["i_av"]>0.5).float().unsqueeze(1)
        s_av=(b["s_av"]>0.5).float().unsqueeze(1)
        avail=torch.stack([t_av,i_av,s_av],dim=2).squeeze(1)
        w=torch.softmax(self.log_weights,dim=0).unsqueeze(0).expand(avail.size(0),3)
        w=w*avail; w=w/w.sum(1,keepdim=True).clamp(min=1e-8)
        p=w[:,0:1]*p_s + w[:,1:2]*p_i + w[:,2:3]*p_q
        return torch.log(p.clamp(min=1e-8))

def fit_branch(model, name, tr_s, va_s, epochs, lr, lr_bb=None):
    """Train one branch model to convergence, save best weights."""
    tr=lf_loader(tr_s,True); va=lf_loader(va_s,False)
    bb=[p for n,p in model.named_parameters() if "backbone" in n]
    hd=[p for n,p in model.named_parameters() if "backbone" not in n]
    groups=[{"params":hd,"lr":lr}]
    if bb and lr_bb: groups.append({"params":bb,"lr":lr_bb})
    opt=torch.optim.AdamW(groups,weight_decay=cfg.WEIGHT_DECAY)
    scaler=make_scaler()
    best,wait=-1.0,0; path=os.path.join(OUT_DIR,"models",name+".pt")
    for ep in range(1,epochs+1):
        t0=time.time(); tl=run_epoch(model,tr,opt,scaler)
        ys,ps=predict(model,va); vf1=f1_score(ys,ps,average="macro")
        print("%s epoch %2d/%d | loss=%.4f | val-F1=%.4f | %.0fs" % (name,ep,epochs,tl,vf1,time.time()-t0))
        if vf1>best: best=vf1; wait=0; torch.save(model.state_dict(),path); print("  → best saved")
        else:
            wait+=1
            if wait>=cfg.PATIENCE: print("Early stop"); break
    model.load_state_dict(torch.load(path,map_location=device))
    return best

# %% Late fusion — train three branches independently

print("\n--- BRANCH 1/3: Static MLP ---")
print("Trains on the 400-dim permission/API feature vector.")
static_b = StaticBranch().to(device)
static_m = UnimodalModel(static_b,"tabular").to(device)
fit_branch(static_m,"lf_static",avail(train_samples,"tabular"),avail(val_samples,"tabular"),cfg.LF_EPOCHS_STATIC,cfg.LF_LR_HEAD)

print("\n--- BRANCH 2/3: Image CNN (EfficientNet-B0) ---")
print("Trains on the 256x256 RGB DEX bytecode images.")
print("Backbone LR=%.0e (pretrained), head LR=%.0e (new layers)" % (cfg.LF_LR_BACKBONE, cfg.LF_LR_HEAD))
image_b = ImageBranch().to(device)
image_m = UnimodalModel(image_b,"image").to(device)
fit_branch(image_m,"lf_image",avail(train_samples,"image"),avail(val_samples,"image"),cfg.LF_EPOCHS_BRANCH,cfg.LF_LR_HEAD,cfg.LF_LR_BACKBONE)

print("\n--- BRANCH 3/3: Sequence Transformer ---")
print("Trains on the ordered API-call sequences (up to 512 tokens).")
seq_b = SequenceBranch(len(TR_VOCAB)).to(device)
seq_m = UnimodalModel(seq_b,"sequence").to(device)
fit_branch(seq_m,"lf_seq",avail(train_samples,"sequence"),avail(val_samples,"sequence"),cfg.LF_EPOCHS_BRANCH,cfg.LF_LR_HEAD)

# %% Late fusion — train combination weights

print("\n--- FUSION WEIGHTS ---")
print("Branches are now FROZEN. Only the 3 scalar combination weights are trained.")
print("This takes very little time since only 3 parameters are updated.")

for m in [static_m, image_m, seq_m]:
    for p in m.parameters(): p.requires_grad = False

lf_model = LateFusionModel(static_m, image_m, seq_m).to(device)
opt_lf = torch.optim.Adam([lf_model.log_weights], lr=cfg.LF_LR_HEAD)
tr_ldr = lf_loader(train_samples, True)
va_ldr = lf_loader(val_samples, False)

lf_best, lf_wait = -1.0, 0
lf_losses, lf_f1s = [], []
LF_PATH = os.path.join(OUT_DIR, "models", "late_fusion.pt")

for ep in range(1, cfg.LF_EPOCHS_FUSION+1):
    t0=time.time(); lf_model.train(); total,n=0.0,0
    for b in tr_ldr:
        b=to_dev(b)
        loss=F.nll_loss(lf_model(b),b["label"])
        opt_lf.zero_grad(set_to_none=True); loss.backward(); opt_lf.step()
        total+=loss.item(); n+=1
    ys,ps=predict(lf_model,va_ldr)
    vf1=f1_score(ys,ps,average="macro")
    lf_losses.append(total/max(n,1)); lf_f1s.append(vf1)
    print("LF fusion epoch %2d/%d | loss=%.4f | val-F1=%.4f | %.0fs" % (ep,cfg.LF_EPOCHS_FUSION,total/max(n,1),vf1,time.time()-t0))
    if vf1>lf_best: lf_best=vf1; lf_wait=0; torch.save(lf_model.state_dict(),LF_PATH); print("  → best saved")
    else:
        lf_wait+=1
        if lf_wait>=cfg.PATIENCE: print("Early stop"); break

lf_model.load_state_dict(torch.load(LF_PATH, map_location=device))
w = torch.softmax(lf_model.log_weights, dim=0).detach().cpu()
print("\nLearned branch weights:")
print("  static=%.3f  image=%.3f  sequence=%.3f" % (w[0].item(), w[1].item(), w[2].item()))
print("(Higher weight = that branch's predictions matter more)")

# %% Late fusion — evaluation
print("\n--- Late Fusion Evaluation ---")
ys, ps = predict(lf_model, lf_loader(SPLITS["test"], False))
RESULTS["late_fusion_test"] = report_metrics(ys, ps, "Late Fusion @ test")

if ROB_VALID:
    for split in ["adv", "obfus"]:
        ys, ps = predict(lf_model, lf_loader(SPLITS[split], False))
        RESULTS["late_fusion_"+split] = report_metrics(ys, ps, "Late Fusion @ "+split)
        print("  Degradation vs test: %+.4f" % (RESULTS["late_fusion_"+split]["macro_f1"] - RESULTS["late_fusion_test"]["macro_f1"]))

# %% Final comparison and outputs
# ============================================================
# Compare early vs late fusion and save all outputs
# ============================================================

print("\n" + "="*60)
print("FINAL COMPARISON: Early Fusion vs Late Fusion")
print("="*60)
ef_test = RESULTS["early_fusion_test"]["macro_f1"]
lf_test = RESULTS["late_fusion_test"]["macro_f1"]
print("%-30s macro-F1 = %.4f" % ("Early Fusion (MLP on flat vector)", ef_test))
print("%-30s macro-F1 = %.4f" % ("Late Fusion  (3 deep encoders)", lf_test))
print("%-30s          %+.4f" % ("Late - Early", lf_test - ef_test))
if ROB_VALID:
    for split in ["adv", "obfus"]:
        ef = RESULTS.get("early_fusion_"+split,{}).get("macro_f1",0)
        lf = RESULTS.get("late_fusion_"+split,{}).get("macro_f1",0)
        print("\n%s split:" % split)
        print("  Early Fusion: %.4f (drop: %+.4f)" % (ef, ef-ef_test))
        print("  Late Fusion:  %.4f (drop: %+.4f)" % (lf, lf-lf_test))

# Save results JSON
rp = os.path.join(OUT_DIR, "fusion_comparison_results.json")
with open(rp, "w") as fh: json.dump(RESULTS, fh, indent=2)
print("\nResults saved to:", rp)

# --- Side-by-side confusion matrices ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, key, title in [
    (axes[0], "early_fusion_test", "Early Fusion (test)"),
    (axes[1], "late_fusion_test",  "Late Fusion (test)")]:
    cm = np.array(RESULTS[key]["confusion"])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(cfg.NUM_CLASSES)); ax.set_yticks(range(cfg.NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    for i in range(cfg.NUM_CLASSES):
        for j in range(cfg.NUM_CLASSES):
            ax.text(j,i,cm[i,j],ha="center",va="center",fontsize=8,
                    color="white" if cm[i,j]>cm.max()/2 else "black")
    mf1 = RESULTS[key]["macro_f1"]
    ax.set_title("%s\nmacro-F1=%.4f" % (title, mf1))
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.suptitle("Early Fusion vs Late Fusion — Confusion Matrices", fontsize=13)
fig.tight_layout()
cp = os.path.join(OUT_DIR, "fusion_comparison_confusion.png")
fig.savefig(cp, dpi=130); plt.close(fig)
print("Confusion matrices saved to:", cp)

# --- Training curves ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(ef_losses, color="steelblue", label="Early Fusion loss")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("focal loss")
axes[0].set_title("Early Fusion — Training Loss"); axes[0].legend(); axes[0].grid(True,alpha=0.3)
axes[1].plot(ef_f1s, color="steelblue", label="Early Fusion val-F1")
axes[1].plot(lf_f1s, color="darkorange", linestyle="--", label="Late Fusion fusion val-F1")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("macro-F1")
axes[1].set_title("Validation Macro-F1 (fusion stage)"); axes[1].legend(); axes[1].grid(True,alpha=0.3)
fig.suptitle("Training Curves", fontsize=13)
fig.tight_layout()
tp = os.path.join(OUT_DIR, "fusion_comparison_training_curve.png")
fig.savefig(tp, dpi=130); plt.close(fig)
print("Training curves saved to:", tp)

print("\nDONE. All outputs saved to:", OUT_DIR)