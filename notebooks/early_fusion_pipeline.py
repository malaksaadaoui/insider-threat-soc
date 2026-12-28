# %% [markdown]
# # Early Fusion Multimodal Android Malware Classifier
#
# ## What is Early Fusion?
#
# Early fusion concatenates ALL modalities into ONE big vector BEFORE any
# deep learning encoder sees them. A single MLP then classifies the combined
# vector. This is the simplest possible multimodal approach.
#
# Compare this to:
# - Late fusion (separate deep models per modality, combine predictions at the end)
# - Intermediate fusion (separate encoders, combine embeddings in the middle)
#
# ## Our three modalities and how we flatten them
#
# 1. TABULAR (static features): already a 400-dim vector — use directly
# 2. IMAGE (DEX bytecode as RGB PNG): compute 3 statistics per pixel channel
#    (mean, std, entropy) across the image → 9 numbers. Fast, no CNN needed.
# 3. SEQUENCE (API call string): count how often each vocabulary token appears
#    (bag-of-words) → top-N token frequencies → fixed-size vector
#
# Final input to the MLP = [tabular_400 | image_9 | sequence_N] concatenated
#
# ## Why compare early vs late fusion?
#
# - Early fusion: one model sees everything at once; can learn cross-modal
#   interactions from the start; but loses spatial/sequential structure
# - Late fusion: each modality gets a specialized deep encoder; more expressive
#   but more complex and slower to train
#
# A good project shows BOTH and explains which works better and why.
#
# Dataset: haotienducanh/multimodal-cic-andmal2020

# %% Setup and configuration
# ============================================================
# Standard library and ML imports
# ============================================================
import os, sys, json, random, time, warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

print("torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
# If CUDA is False here, restart the kernel after enabling GPU in Settings

@dataclass
class Config:
    # ---- Reproducibility ----
    SEED: int = 42           # Fixed seed for all random operations

    # ---- Quick smoke test ----
    # Set to True for a 2-epoch run on 100 samples per class to verify
    # the pipeline works before spending GPU hours on the full run
    QUICK_TEST: bool = False

    # ---- Training ----
    BATCH_SIZE: int = 256    # Early fusion uses an MLP → bigger batches are fine
    EPOCHS: int = 50         # MLP trains fast; more epochs than deep models
    LR: float = 1e-3         # Learning rate for AdamW
    WEIGHT_DECAY: float = 1e-4

    # ---- Early fusion feature sizes ----
    # How many top-frequency tokens to use as bag-of-words features
    # Higher = more information but larger input vector
    BOW_SIZE: int = 500      # top-500 API call tokens → 500-dim BoW vector
    # Image statistics: mean + std + entropy for R, G, B = 9 features total
    IMG_STATS_DIM: int = 9

    # ---- Model ----
    DROPOUT: float = 0.3
    FOCAL_GAMMA: float = 2.0 # Focal loss focusing parameter

    # ---- Validation ----
    VAL_RATIO: float = 0.1   # 10% of training data for validation
    PATIENCE: int = 6        # Stop training if no improvement for 6 epochs

    # ---- Classes ----
    NUM_CLASSES: int = 5

cfg = Config()
if cfg.QUICK_TEST:
    cfg.EPOCHS = 2
    print("QUICK_TEST mode: 2 epochs, subsampled data")

def set_seed(s):
    """Make all random operations reproducible."""
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

set_seed(cfg.SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---- Dataset paths ----
# Kaggle mounts datasets under /kaggle/input/
# The exact path varies by account; we try several candidates and also
# do a recursive glob as a fallback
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
    "Dataset not found. On Kaggle: attach haotienducanh/multimodal-cic-andmal2020 "
    "as input, then Restart & Run All.")

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
print("Dataset path:", BASE_DIR)
print("Output path:", OUT_DIR)

CLASS_NAMES = ["adware", "banking", "benign", "riskware", "sms"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_CLASSES = 5

# %% Data loading
# ============================================================
# Load all three modalities from disk
# ============================================================

def load_labels():
    """
    Load the ground-truth labels from hash_to_class.json.

    The file maps each app's SHA256 hash to its malware family name.
    Example: {"002fb78...": "adware", "c612a7e...": "sms", ...}

    We convert the class name to an integer index (0-4) for PyTorch.
    """
    with open(os.path.join(BASE_DIR, "hash_to_class.json")) as fh:
        raw = json.load(fh)
    return {h: CLASS_TO_IDX[c] for h, c in raw.items() if c in CLASS_TO_IDX}

def load_tabular(split):
    """
    Load static analysis features from the tabular CSV.

    The CSV has 402 columns:
    - apk_name: the app hash (identifier, not a feature)
    - 400 static features: permission flags, intent indicators, API presence, etc.
    - Class: the label (we use hash_to_class.json instead, more reliable)

    Returns: {hash: np.array(400,)} and the feature dimension (400)
    """
    df = pd.read_csv(os.path.join(BASE_DIR, "Tabular", split + "-tabular.csv"))
    # Drop the identifier and label columns; keep the 400 feature columns
    drop_cols = ["apk_name"] + (["Class"] if "Class" in df.columns else [])
    feats = df.drop(columns=drop_cols).fillna(0.0).astype("float32")
    hashes = [str(h) for h in df["apk_name"].tolist()]
    return dict(zip(hashes, feats.to_numpy())), feats.shape[1]

def load_sequences(split):
    """
    Load API-call sequences from the sequence JSON.

    The JSON structure (verified against the actual files):
    {
        "GMLnames": {"0": "hash_a", "1": "hash_b", ...},  <- index to hash map
        "Label":    {"0": "onCreate run toString ...",     <- actual sequences
                     "1": "startActivity connect ...", ...},
        "Class":    {"0": "sms", "1": "adware", ...}      <- labels (we don't use this)
    }

    Each sequence is a space-separated string of Android API method names
    that the app called during dynamic sandbox execution.
    Example: "onCreate startActivity getDeviceId connect sendto"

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
    Build an index from app hash to image file path.

    Images live at: Image/<split>/<class>/<hash>.png
    Example: Image/train/adware/002fb78...png

    We just record the path here; the image is loaded when needed
    to avoid loading 11k+ images into RAM at once.

    Returns: {hash: "/path/to/image.png"}
    """
    index = {}
    base = os.path.join(BASE_DIR, "Image", split)
    if not os.path.isdir(base):
        return index
    for cls in os.listdir(base):
        d = os.path.join(base, cls)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith(".png"):
                index[fn[:-4]] = os.path.join(d, fn)
    return index

# Load everything
LABELS = load_labels()
SPLITS = {}
FEAT_DIM = None

print("\nLoading data for all splits...")
for split in ["train", "test", "adv", "obfus"]:
    tab, fd = load_tabular(split)
    seq = load_sequences(split)
    img = load_image_index(split)
    if FEAT_DIM is None:
        FEAT_DIM = fd
    # Union of all hashes that appear in ANY modality, filtered to known labels
    hashes = (set(tab) | set(seq) | set(img)) & set(LABELS)
    samples = [
        {"hash": h, "label": LABELS[h],
         "tabular": tab.get(h),    # np.array(400,) or None
         "sequence": seq.get(h),   # "api call string" or None
         "image": img.get(h)}      # "/path/to/file.png" or None
        for h in hashes
    ]
    SPLITS[split] = samples
    print("  %s: %d apps | tabular=%d | sequence=%d | image=%d" % (
        split, len(samples),
        sum(s["tabular"] is not None for s in samples),
        sum(s["sequence"] is not None for s in samples),
        sum(s["image"] is not None for s in samples)))
print("Static feature dimension:", FEAT_DIM)

# %% Leakage verification
# ============================================================
# CRITICAL: verify no app hash appears in both train and test/adv/obfus
# If an app is in both train and test, the model memorizes it and
# results are artificially inflated (data leakage).
# ============================================================

print("\nVerifying hash disjointness (leakage check)...")
tr_h = set(s["hash"] for s in SPLITS["train"])
te_h = set(s["hash"] for s in SPLITS["test"])

train_test_overlap = tr_h & te_h
assert not train_test_overlap, \
    "LEAKAGE: %d hashes appear in both train and test!" % len(train_test_overlap)
print("  train ∩ test = 0 ✓")

ROB_VALID = True
for other in ["adv", "obfus"]:
    oh = set(s["hash"] for s in SPLITS[other])
    overlap = tr_h & oh
    if overlap:
        ROB_VALID = False
        print("  WARNING: train ∩ %s = %d (robustness results INVALID)" % (other, len(overlap)))
    else:
        print("  train ∩ %s = 0 ✓" % other)

# adv and obfus are the SAME test apps, just perturbed/obfuscated
adv_test = set(s["hash"] for s in SPLITS["adv"])
print("  test ∩ adv = %d (same apps, different perturbation)" % len(te_h & adv_test))

# %% Train/validation split
# ============================================================
# Split training data into train (90%) and validation (10%)
# IMPORTANT: stratified by class so each class is proportionally
# represented in both sets. NOT random by row (which would cause
# imbalanced splits on imbalanced data).
# ============================================================

def stratified_split(samples, val_ratio, seed):
    """
    Split samples into train/val while maintaining class proportions.
    Groups by class first, then takes val_ratio from each class.
    """
    by_cls = defaultdict(list)
    for s in samples:
        by_cls[s["label"]].append(s)
    rng = random.Random(seed)
    tr, va = [], []
    for cls in sorted(by_cls):
        lst = list(by_cls[cls])
        rng.shuffle(lst)
        k = max(1, int(len(lst) * val_ratio))
        va.extend(lst[:k])   # first k = validation
        tr.extend(lst[k:])   # rest = training
    return tr, va

train_samples, val_samples = stratified_split(SPLITS["train"], cfg.VAL_RATIO, cfg.SEED)

if cfg.QUICK_TEST:
    # Subsample for a fast smoke run: 100 samples per class
    def subsample(samples, n_per_class):
        by_cls = defaultdict(list)
        for s in samples:
            by_cls[s["label"]].append(s)
        rng = random.Random(cfg.SEED)
        out = []
        for cls in sorted(by_cls):
            lst = list(by_cls[cls]); rng.shuffle(lst)
            out.extend(lst[:n_per_class])
        return out
    train_samples = subsample(train_samples, 100)
    val_samples = subsample(val_samples, 30)
    for k in ["test", "adv", "obfus"]:
        SPLITS[k] = subsample(SPLITS[k], 50)
    print("QUICK_TEST: data subsampled to", len(train_samples), "train samples")

# Class distribution and weights
cnt = Counter(s["label"] for s in train_samples)
total = sum(cnt.values())
print("\nTraining set class distribution:")
for i, name in enumerate(CLASS_NAMES):
    print("  %s: %d samples" % (name, cnt.get(i, 0)))

# Inverse-frequency class weights: minority classes (adware=1061) get
# higher weight than majority classes (sms=3341) so the loss treats
# every class equally despite imbalance
class_weights = torch.tensor(
    [total / (NUM_CLASSES * cnt.get(i, 1)) for i in range(NUM_CLASSES)],
    dtype=torch.float32)
class_weights = class_weights / class_weights.mean()
print("\nClass weights (higher = rarer class gets more attention):")
for i, name in enumerate(CLASS_NAMES):
    print("  %s: %.3f" % (name, class_weights[i].item()))

# %% Build early fusion features
# ============================================================
# This is the core of EARLY FUSION (Option A):
# Convert each modality to a fixed-size numeric vector,
# then concatenate them into one large input vector.
#
# The three feature extractors:
# 1. Tabular: already 400 numbers → use as-is
# 2. Image: load PNG → compute 9 statistics (no CNN!)
# 3. Sequence: count token frequencies → top-BOW_SIZE counts
# ============================================================

print("\nBuilding bag-of-words vocabulary from training sequences...")

def build_bow_vocab(sequences, max_size):
    """
    Build a bag-of-words vocabulary from API call sequences.

    Counts how often each API token appears across ALL training sequences,
    then keeps only the top max_size most frequent ones.

    Why only training sequences? Because using test data to build the
    vocabulary would leak test information into the model.

    Example output: {"run": 0, "toString": 1, "init": 2, ...}
    """
    counter = Counter()
    for seq in sequences:
        counter.update(seq.split())
    # Keep top max_size tokens; index 0 = most frequent
    vocab = {tok: i for i, (tok, _) in enumerate(counter.most_common(max_size))}
    return vocab

train_seqs = [s["sequence"] for s in train_samples if s["sequence"]]
BOW_VOCAB = build_bow_vocab(train_seqs, cfg.BOW_SIZE)
print("  Vocabulary built: %d tokens (from %d training sequences)" % (len(BOW_VOCAB), len(train_seqs)))
print("  Top 10 most common tokens:", list(BOW_VOCAB.keys())[:10])

def extract_bow_features(sequence, vocab, bow_size):
    """
    Convert an API call sequence string to a bag-of-words frequency vector.

    'run toString init run equals run' with vocab={'run':0,'toString':1,'init':2}
    → [3, 1, 1, 0, ...] (counts, padded to bow_size)

    This loses ordering (we don't know that 'run' came before 'toString')
    but is fast and simple. The Late Fusion model's Transformer preserves order.
    """
    vec = np.zeros(bow_size, dtype=np.float32)
    if sequence:
        for tok in sequence.split():
            if tok in vocab:
                vec[vocab[tok]] += 1.0
        # Normalize by total tokens so longer sequences don't dominate
        total = vec.sum()
        if total > 0:
            vec /= total
    return vec

def extract_image_features(image_path):
    """
    Extract 9 simple statistics from a DEX bytecode image.

    The image is the app's Dalvik bytecode rendered as an RGB PNG.
    Instead of running a CNN (which needs GPU and many epochs), we
    compute basic statistics per channel:
    - Mean pixel value: overall brightness/density of the channel
    - Std deviation: how much variation exists (packed code has low std)
    - Entropy: information content (random-looking = high entropy = possibly packed)

    For R, G, B channels → 3 channels × 3 stats = 9 features total.

    Why this works: malware families often have characteristic byte patterns
    that show up as consistent statistics even without spatial CNN processing.
    """
    if image_path is None:
        return np.zeros(cfg.IMG_STATS_DIM, dtype=np.float32)
    try:
        with Image.open(image_path) as im:
            arr = np.array(im.convert("RGB"), dtype=np.float32) / 255.0
            # arr shape: (H, W, 3)
            features = []
            for c in range(3):  # R, G, B
                channel = arr[:, :, c].flatten()
                mean = channel.mean()
                std = channel.std()
                # Entropy approximation using histogram
                hist, _ = np.histogram(channel, bins=256, range=(0, 1))
                hist = hist / (hist.sum() + 1e-8)
                entropy = -np.sum(hist * np.log2(hist + 1e-8))
                features.extend([mean, std, entropy])
            return np.array(features, dtype=np.float32)
    except Exception:
        # Corrupt or missing image → return zeros
        return np.zeros(cfg.IMG_STATS_DIM, dtype=np.float32)

def build_early_fusion_vector(sample, bow_vocab, bow_size, feat_dim):
    """
    Build the complete early fusion input vector for one sample.

    Concatenates:
    [tabular_400 | image_9 | bow_sequence_500] = 909-dim vector

    If a modality is missing, that portion is zeros.
    The model still gets a fixed-size input regardless of missing modalities.
    """
    # --- Tabular: 400-dim static features ---
    if sample["tabular"] is not None:
        tab_vec = sample["tabular"].astype(np.float32)
    else:
        tab_vec = np.zeros(feat_dim, dtype=np.float32)

    # --- Image: 9-dim statistics ---
    img_vec = extract_image_features(sample["image"])

    # --- Sequence: BOW_SIZE-dim bag-of-words ---
    bow_vec = extract_bow_features(sample["sequence"], bow_vocab, bow_size)

    # Concatenate all three into one vector
    return np.concatenate([tab_vec, img_vec, bow_vec])

# Pre-compute all feature vectors for efficiency
# (Unlike deep models, MLP input can be precomputed and stored in RAM)
print("\nPre-computing early fusion vectors for all splits...")
print("  Input vector size: %d (tabular=%d + image=%d + bow=%d)" % (
    FEAT_DIM + cfg.IMG_STATS_DIM + cfg.BOW_SIZE,
    FEAT_DIM, cfg.IMG_STATS_DIM, cfg.BOW_SIZE))

FUSION_DIM = FEAT_DIM + cfg.IMG_STATS_DIM + cfg.BOW_SIZE

for split_name in ["train", "test", "adv", "obfus"]:
    t0 = time.time()
    for s in SPLITS[split_name]:
        s["fusion_vec"] = build_early_fusion_vector(s, BOW_VOCAB, cfg.BOW_SIZE, FEAT_DIM)
    print("  %s: done in %.0fs" % (split_name, time.time() - t0))

# Also pre-compute for train_samples and val_samples (they share objects with SPLITS["train"])
print("  Feature vectors pre-computed for all %d apps" % (
    sum(len(SPLITS[k]) for k in SPLITS)))

# %% Dataset and DataLoader
# ============================================================
# PyTorch Dataset wraps our pre-computed fusion vectors
# so the training loop can iterate over mini-batches
# ============================================================

class EarlyFusionDataset(Dataset):
    """
    Simple dataset that returns pre-computed fusion vectors and labels.

    Unlike the deep model datasets, there's no on-the-fly image loading
    or sequence tokenization — everything was pre-computed above.
    This makes training much faster.
    """
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return {
            "x": torch.from_numpy(s["fusion_vec"]),           # FloatTensor[FUSION_DIM]
            "label": torch.tensor(s["label"], dtype=torch.long)  # int 0-4
        }

def make_loader(samples, training, batch_size=None):
    """Create a DataLoader for a list of samples."""
    ds = EarlyFusionDataset(samples)
    return DataLoader(
        ds,
        batch_size=batch_size or cfg.BATCH_SIZE,
        shuffle=training,
        num_workers=2,
        pin_memory=True,
        drop_last=training and len(ds) > 10
    )

# %% Early fusion MLP model
# ============================================================
# A single MLP that takes the concatenated 909-dim vector
# and classifies it into one of 5 malware families.
#
# Architecture:
# [909] → Linear(909→512) → BatchNorm → ReLU → Dropout
#       → Linear(512→256) → BatchNorm → ReLU → Dropout
#       → Linear(256→128) → BatchNorm → ReLU → Dropout
#       → Linear(128→5)   → logits
#
# BatchNorm: normalizes each layer's activations, stabilizes training
# Dropout: randomly zeros neurons during training to prevent overfitting
# ReLU: non-linear activation that lets the network learn complex patterns
# ============================================================

class EarlyFusionMLP(nn.Module):
    """
    Multi-layer perceptron for early fusion multimodal classification.

    Takes a concatenated [tabular | image_stats | bow_sequence] vector
    and classifies it into one of 5 Android malware families.
    """
    def __init__(self, input_dim, num_classes, dropout):
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1: compress 909 → 512
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Layer 2: compress 512 → 256
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Layer 3: compress 256 → 128
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Output layer: 128 → 5 class logits (no softmax here;
            # CrossEntropyLoss applies softmax internally)
            nn.Linear(128, num_classes)
        )

    def forward(self, batch):
        return self.net(batch["x"])

model = EarlyFusionMLP(FUSION_DIM, NUM_CLASSES, cfg.DROPOUT).to(device)

# Count trainable parameters
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("\nEarly Fusion MLP architecture:")
print("  Input dimension:", FUSION_DIM)
print("  Trainable parameters: {:,}".format(n_params))
print("  (Compare: EfficientNet-B0 has ~5.3M params; this MLP has far fewer)")

# %% Loss function and training utilities
# ============================================================
# Focal Loss: a variant of cross-entropy that down-weights easy examples
# and focuses training on hard, misclassified examples.
#
# Standard cross-entropy: -log(p_correct)
# Focal loss: -(1 - p_correct)^gamma * log(p_correct)
#
# When gamma=2: if the model is already 90% confident (easy example),
# the loss is multiplied by (1-0.9)^2 = 0.01 — almost ignored.
# If the model is only 20% confident (hard example), loss is multiplied
# by (1-0.2)^2 = 0.64 — still given significant weight.
#
# Combined with class weights: rare classes (adware) get higher base weight.
# ============================================================

class FocalLoss(nn.Module):
    """
    Multi-class focal loss with optional class weights.

    Args:
        gamma: focusing parameter (0 = standard cross-entropy, 2 = standard focal)
        weight: class weight tensor [num_classes], higher = rarer class
    """
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        if weight is not None:
            self.register_buffer("w", weight)
        else:
            self.w = None

    def forward(self, logits, target):
        # Per-sample cross-entropy loss (no reduction yet)
        ce = F.cross_entropy(logits, target, weight=self.w, reduction="none")
        # p_t = probability assigned to the correct class
        pt = torch.exp(-ce)
        # Focal weight: downweight easy examples (high pt), upweight hard ones
        focal_weight = (1.0 - pt) ** self.gamma
        return (focal_weight * ce).mean()

criterion = FocalLoss(cfg.FOCAL_GAMMA, class_weights.to(device))

# Mixed precision training: uses float16 on GPU for faster computation
# with float32 for numerically sensitive operations
use_amp = device.type == "cuda"

def to_device(batch):
    """Move all tensors in a batch dict to the target device (GPU/CPU)."""
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

def run_epoch(model, loader, optimizer=None, scaler=None):
    """
    Run one pass through the data (training or evaluation).

    If optimizer is provided: training mode (compute gradients, update weights)
    If optimizer is None: evaluation mode (no gradients, no weight updates)

    Returns: mean loss over the epoch
    """
    model.train(optimizer is not None)
    total_loss, n_batches = 0.0, 0
    for batch in loader:
        batch = to_device(batch)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch)
            loss = criterion(logits, batch["label"])
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)

@torch.no_grad()
def predict(model, loader):
    """
    Run inference on a DataLoader and return true labels and predictions.

    Returns:
        ys: numpy array of true class indices
        ps: numpy array of predicted class indices
    """
    model.eval()
    ys, ps = [], []
    for batch in loader:
        batch = to_device(batch)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch)
        ps.extend(logits.argmax(dim=1).tolist())
        ys.extend(batch["label"].tolist())
    return np.array(ys), np.array(ps)

def report_metrics(ys, ps, title=""):
    """
    Compute and print evaluation metrics.

    Why macro-F1 and not accuracy?
    - Accuracy is misleading with imbalanced classes.
      Example: if 40% of test apps are sms, a model that predicts
      "sms" for everything gets 40% accuracy but is useless.
    - Macro-F1 computes F1 per class then averages, treating each
      class equally regardless of how many samples it has.

    Returns a dict with macro_f1 and the confusion matrix.
    """
    mf1 = f1_score(ys, ps, average="macro")
    print("\n[%s]" % title)
    print("  Macro-F1: %.4f" % mf1)
    print(classification_report(ys, ps, target_names=CLASS_NAMES, digits=3, zero_division=0))
    return {
        "macro_f1": float(mf1),
        "confusion": confusion_matrix(ys, ps, labels=list(range(NUM_CLASSES))).tolist()
    }

# %% Train the early fusion model
# ============================================================
# Full training loop with:
# - AdamW optimizer (Adam with weight decay for regularization)
# - ReduceLROnPlateau: halve the learning rate when validation stops improving
# - Early stopping: stop when validation macro-F1 hasn't improved for PATIENCE epochs
# - Checkpointing: save the best model weights to disk
# ============================================================

print("\n" + "="*60)
print("TRAINING: Early Fusion MLP")
print("  Input: %d-dim vector (tabular=%d + image=%d + bow=%d)" % (
    FUSION_DIM, FEAT_DIM, cfg.IMG_STATS_DIM, cfg.BOW_SIZE))
print("  Architecture: MLP with 4 layers (512→256→128→5)")
print("  Loss: Focal loss (gamma=%.1f) + class weights" % cfg.FOCAL_GAMMA)
print("="*60)

optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)

# Reduce learning rate by factor 0.5 if validation F1 doesn't improve for 3 epochs
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3, verbose=True)

try:
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
except Exception:
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

train_loader = make_loader(train_samples, training=True)
val_loader = make_loader(val_samples, training=False)

best_val_f1 = -1.0
wait = 0
train_losses = []
val_f1s = []
MODEL_PATH = os.path.join(OUT_DIR, "models", "early_fusion.pt")

for epoch in range(1, cfg.EPOCHS + 1):
    t0 = time.time()
    train_loss = run_epoch(model, train_loader, optimizer, scaler)
    ys_val, ps_val = predict(model, val_loader)
    val_f1 = f1_score(ys_val, ps_val, average="macro")
    elapsed = time.time() - t0

    train_losses.append(train_loss)
    val_f1s.append(val_f1)

    print("Epoch %3d/%d | loss=%.4f | val-macro-F1=%.4f | lr=%.2e | %.0fs" % (
        epoch, cfg.EPOCHS, train_loss, val_f1,
        optimizer.param_groups[0]["lr"], elapsed))

    scheduler.step(val_f1)

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        wait = 0
        torch.save(model.state_dict(), MODEL_PATH)
        print("  → New best! Saved to %s" % MODEL_PATH)
    else:
        wait += 1
        if wait >= cfg.PATIENCE:
            print("Early stopping: no improvement for %d epochs." % cfg.PATIENCE)
            break

# Restore best weights for evaluation
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
print("\nTraining complete. Best validation macro-F1: %.4f" % best_val_f1)

# %% Evaluate on the test split
# ============================================================
# Main result: how well does the early fusion model classify
# held-out test apps it has never seen during training?
# ============================================================

print("\n" + "="*60)
print("EVALUATION: Early Fusion MLP on test split")
print("="*60)

RESULTS = {}
ys_test, ps_test = predict(model, make_loader(SPLITS["test"], False))
RESULTS["early_fusion_test"] = report_metrics(ys_test, ps_test, "Early Fusion @ test")

# %% Ablation: individual modality contributions
# ============================================================
# How much does each modality contribute?
# We test by zeroing out one modality at a time and re-evaluating.
#
# This is similar to Experiment E2 in the original notebook but
# done at the FEATURE level (zero out the relevant vector segment)
# rather than setting an availability flag.
# ============================================================

print("\n" + "="*60)
print("ABLATION: contribution of each modality (zero-out test)")
print("="*60)
print("(Zeros out one modality's features; model still runs with the other two)")

def zero_modality(samples, modality, feat_dim, bow_size, img_dim):
    """
    Create modified test samples with one modality zeroed out.

    tabular: zero the first feat_dim values of fusion_vec
    image:   zero the next img_dim values
    sequence: zero the last bow_size values
    """
    import copy
    modified = []
    tab_end = feat_dim
    img_end = feat_dim + img_dim
    for s in samples:
        s2 = dict(s)
        vec = s["fusion_vec"].copy()
        if modality == "tabular":
            vec[:tab_end] = 0.0
        elif modality == "image":
            vec[tab_end:img_end] = 0.0
        elif modality == "sequence":
            vec[img_end:] = 0.0
        s2["fusion_vec"] = vec
        modified.append(s2)
    return modified

full_f1 = RESULTS["early_fusion_test"]["macro_f1"]
for mod in ["tabular", "image", "sequence"]:
    zeroed = zero_modality(SPLITS["test"], mod, FEAT_DIM, cfg.BOW_SIZE, cfg.IMG_STATS_DIM)
    ys, ps = predict(model, make_loader(zeroed, False))
    mf1 = f1_score(ys, ps, average="macro")
    delta = mf1 - full_f1
    print("  Zero out %-10s → macro-F1=%.4f (change: %+.4f)" % (mod, mf1, delta))
    RESULTS["ablation_zero_" + mod] = {"macro_f1": float(mf1), "delta": float(delta)}

# %% Adversarial and obfuscation robustness (Experiment E3)
# ============================================================
# Test on the adv and obfus splits:
# - adv:   same test apps but adversarially perturbed to fool classifiers
# - obfus: same test apps but with code obfuscation (renamed methods, etc.)
#
# Results are only valid if no train/adv or train/obfus overlap (checked above).
# ============================================================

print("\n" + "="*60)
print("ROBUSTNESS: adversarial and obfuscation splits")
print("="*60)

if ROB_VALID:
    for split in ["adv", "obfus"]:
        ys, ps = predict(model, make_loader(SPLITS[split], False))
        RESULTS["early_fusion_" + split] = report_metrics(
            ys, ps, "Early Fusion @ " + split)
        delta = RESULTS["early_fusion_" + split]["macro_f1"] - full_f1
        print("  Degradation vs clean test: %+.4f" % delta)
else:
    print("SKIPPED: leakage detected between train and adv/obfus splits.")
    print("Robustness results would be invalid.")

# %% Save results, plot training curve and confusion matrix
print("\n" + "="*60)
print("SAVING OUTPUTS")
print("="*60)

# Save numerical results to JSON
results_path = os.path.join(OUT_DIR, "early_fusion_results.json")
with open(results_path, "w") as fh:
    json.dump(RESULTS, fh, indent=2)
print("Results saved to:", results_path)

# --- Training curve ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(train_losses, label="train loss", color="steelblue")
ax1.set_xlabel("epoch"); ax1.set_ylabel("focal loss")
ax1.set_title("Training loss"); ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.plot(val_f1s, label="val macro-F1", color="darkorange")
ax2.axhline(best_val_f1, color="red", linestyle="--", label="best=%.4f" % best_val_f1)
ax2.set_xlabel("epoch"); ax2.set_ylabel("macro-F1")
ax2.set_title("Validation macro-F1"); ax2.legend(); ax2.grid(True, alpha=0.3)
fig.suptitle("Early Fusion MLP — Training History", fontsize=13)
fig.tight_layout()
curve_path = os.path.join(OUT_DIR, "early_fusion_training_curve.png")
fig.savefig(curve_path, dpi=130); plt.close(fig)
print("Training curve saved to:", curve_path)

# --- Confusion matrix ---
cm = np.array(RESULTS["early_fusion_test"]["confusion"])
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
ax.set_yticklabels(CLASS_NAMES)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
ax.set_ylabel("True label"); ax.set_xlabel("Predicted label")
ax.set_title("Early Fusion MLP — Confusion Matrix (test split)")
fig.tight_layout()
cm_path = os.path.join(OUT_DIR, "early_fusion_confusion.png")
fig.savefig(cm_path, dpi=130); plt.close(fig)
print("Confusion matrix saved to:", cm_path)

# --- Final summary ---
print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print("Model:        Early Fusion MLP")
print("Input:        %d-dim (tabular=%d, image_stats=%d, bow=%d)" % (
    FUSION_DIM, FEAT_DIM, cfg.IMG_STATS_DIM, cfg.BOW_SIZE))
print("Parameters:   {:,}".format(n_params))
print()
for k, v in RESULTS.items():
    if isinstance(v, dict) and "macro_f1" in v:
        print("  %-35s macro-F1 = %.4f" % (k, v["macro_f1"]))
print()
print("Outputs saved to:", OUT_DIR)
print("DONE.")