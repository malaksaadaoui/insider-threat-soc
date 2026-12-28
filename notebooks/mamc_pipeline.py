# %% [markdown]
# # MAMC - Multimodal Android Malware Classifier
#
# **Dataset:** Multimodal CIC-AndMal2020 (haotienducanh/multimodal-cic-andmal2020)
#
# **How to run on Kaggle:** create a notebook, add the dataset
# haotienducanh/multimodal-cic-andmal2020 as Input, enable GPU, then Run All.
#
# **What it does:**
# - Loads the three modalities (tabular static features, DEX-as-RGB image,
#   API-call sequence), all joined by the app hash.
# - Verifies hash-disjointness (no leakage between train and test/adv/obfus).
# - Trains three single-modality baselines (static MLP, image EfficientNet-B0,
#   sequence Transformer), then fuses them into MAMC with attention gating
#   and modality dropout, fine-tuned end-to-end.
# - Runs the three experiments: E1 unimodal vs multimodal, E2 missing-modality
#   robustness, E3 adversarial/obfuscation robustness on the adv/obfus splits.
# - Saves model weights and a results summary.
#
# Set QUICK_TEST = True for a fast smoke run on a subsample.

# %% Setup and configuration
import os, sys, json, math, random, time, warnings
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

warnings.filterwarnings("ignore")
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())

@dataclass
class Config:
    SEED: int = 42
    QUICK_TEST: bool = False          # True = tiny smoke run (subsample, 2 epochs)
    BATCH_SIZE: int = 32
    EPOCHS_STATIC: int = 25
    EPOCHS_IMAGE: int = 10
    EPOCHS_SEQ: int = 10
    EPOCHS_FUSION: int = 6
    LR_HEAD: float = 1e-3
    LR_BACKBONE: float = 1e-4
    WEIGHT_DECAY: float = 1e-4
    EMBED_DIM: int = 128
    MAX_SEQ_LEN: int = 512
    MAX_VOCAB: int = 10000
    DROPOUT: float = 0.3
    FOCAL_GAMMA: float = 2.0
    MODALITY_DROPOUT: float = 0.1
    VAL_RATIO: float = 0.1
    PATIENCE: int = 4

cfg = Config()
if cfg.QUICK_TEST:
    cfg.EPOCHS_STATIC = cfg.EPOCHS_IMAGE = cfg.EPOCHS_SEQ = cfg.EPOCHS_FUSION = 2

def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)

set_seed(cfg.SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CANDIDATES = [
    "/kaggle/input/datasets/haotienducanh/multimodal-cic-andmal2020",
    "/kaggle/input/multimodal-cic-andmal2020",
    "/kaggle/input/haotienducanh/multimodal-cic-andmal2020",
    "data", "../data", ".",
]
BASE_DIR = next((p for p in CANDIDATES if os.path.isdir(os.path.join(p, "Tabular"))), None)
if BASE_DIR is None and os.path.isdir("/kaggle/input"):
    import glob
    hits = glob.glob("/kaggle/input/**/Tabular", recursive=True)
    if hits:
        BASE_DIR = os.path.dirname(sorted(hits)[0])
assert BASE_DIR is not None, ("Dataset not found. On Kaggle attach "
    "multimodal-cic-andmal2020 as input; locally extract the zip so data/Tabular exists.")
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
print("BASE_DIR:", BASE_DIR)
print("OUT_DIR:", OUT_DIR)

CLASS_NAMES = ["adware", "banking", "benign", "riskware", "sms"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)

# %% Data loading (structure verified against the actual files)
def load_labels():
    with open(os.path.join(BASE_DIR, "hash_to_class.json")) as fh:
        raw = json.load(fh)
    return {h: CLASS_TO_IDX[c] for h, c in raw.items() if c in CLASS_TO_IDX}

def load_tabular(split):
    # 402 columns: apk_name + 400 static features + Class
    df = pd.read_csv(os.path.join(BASE_DIR, "Tabular", split + "-tabular.csv"))
    drop_cols = ["apk_name"] + (["Class"] if "Class" in df.columns else [])
    feats = df.drop(columns=drop_cols).fillna(0.0).astype("float32")
    hashes = [str(h) for h in df["apk_name"].tolist()]
    return dict(zip(hashes, feats.to_numpy())), feats.shape[1]

def load_sequences(split):
    # Actual structure: {"GMLnames": {idx: hash}, "Label": {idx: seq}, "Class": {idx: cls}}
    with open(os.path.join(BASE_DIR, "Sequence", split + "-sequence.json")) as fh:
        obj = json.load(fh)
    gml = obj.get("GMLnames", {})
    lab = obj.get("Label", {})
    out = {}
    for idx, h in gml.items():
        seq = lab.get(idx)
        if isinstance(seq, str) and seq.strip():
            out[str(h)] = seq
    return out

def load_image_index(split):
    # Image/<split>/<class>/<hash>.png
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

LABELS = load_labels()
SPLITS = {}
FEAT_DIM = None
for split in ["train", "test", "adv", "obfus"]:
    tab, feat_dim = load_tabular(split)
    seq = load_sequences(split)
    img = load_image_index(split)
    if FEAT_DIM is None:
        FEAT_DIM = feat_dim
    samples = []
    for h in (set(tab) | set(seq) | set(img)):
        if h not in LABELS:
            continue
        samples.append({"hash": h, "label": LABELS[h],
                        "tabular": tab.get(h), "sequence": seq.get(h),
                        "image": img.get(h)})
    SPLITS[split] = samples
    n_t = sum(s["tabular"] is not None for s in samples)
    n_s = sum(s["sequence"] is not None for s in samples)
    n_i = sum(s["image"] is not None for s in samples)
    print("%s: %d apps | tabular %d | sequence %d | image %d" %
          (split, len(samples), n_t, n_s, n_i))
print("static feature dim:", FEAT_DIM)

# %% Leakage verification and train/val split
train_hashes = set(s["hash"] for s in SPLITS["train"])
test_hashes = set(s["hash"] for s in SPLITS["test"])
ROBUSTNESS_VALID = True
for other in ["adv", "obfus"]:
    oh = set(s["hash"] for s in SPLITS[other])
    overlap = train_hashes & oh
    print("train n %s overlap: %d" % (other, len(overlap)))
    if overlap:
        ROBUSTNESS_VALID = False
train_test_overlap = train_hashes & test_hashes
print("train n test overlap:", len(train_test_overlap))
assert not train_test_overlap, "train/test leakage detected - re-split required"
if ROBUSTNESS_VALID:
    print("Hash-disjointness PASSED: robustness evaluation (adv/obfus) is valid.")
else:
    print("WARNING: train overlaps adv/obfus - robustness results would be INVALID.")

def stratified_train_val(samples, val_ratio, seed):
    by_cls = defaultdict(list)
    for s in samples:
        by_cls[s["label"]].append(s)
    rng = random.Random(seed)
    tr, va = [], []
    for cls in sorted(by_cls):
        lst = list(by_cls[cls])
        rng.shuffle(lst)
        k = max(1, int(len(lst) * val_ratio))
        va.extend(lst[:k])
        tr.extend(lst[k:])
    return tr, va

train_samples, val_samples = stratified_train_val(SPLITS["train"], cfg.VAL_RATIO, cfg.SEED)

if cfg.QUICK_TEST:
    def subsample(samples, per_class):
        by_cls = defaultdict(list)
        for s in samples:
            by_cls[s["label"]].append(s)
        rng = random.Random(cfg.SEED)
        out = []
        for cls in sorted(by_cls):
            lst = list(by_cls[cls])
            rng.shuffle(lst)
            out.extend(lst[:per_class])
        return out
    train_samples = subsample(train_samples, 150)
    val_samples = subsample(val_samples, 40)
    for k in ["test", "adv", "obfus"]:
        SPLITS[k] = subsample(SPLITS[k], 60)
    print("QUICK_TEST: data subsampled")

cnt = Counter(s["label"] for s in train_samples)
print("train size %d | val size %d" % (len(train_samples), len(val_samples)))
print("train class counts:", {CLASS_NAMES[c]: n for c, n in sorted(cnt.items())})
total = sum(cnt.values())
class_weights = torch.tensor(
    [total / (NUM_CLASSES * cnt.get(i, 1)) for i in range(NUM_CLASSES)],
    dtype=torch.float32)
class_weights = class_weights / class_weights.mean()
print("class weights:", [round(x, 3) for x in class_weights.tolist()])

# %% Vocabulary (built on the training split only)
train_seqs = [s["sequence"] for s in train_samples if s["sequence"]]
print("apps with sequences in train:", len(train_seqs))

def build_vocab(sequences, max_size):
    c = Counter()
    for s in sequences:
        c.update(s.split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, _ in c.most_common(max_size - 2):
        vocab[tok] = len(vocab)
    return vocab

VOCAB = build_vocab(train_seqs, cfg.MAX_VOCAB)
print("vocabulary size:", len(VOCAB))

# %% Dataset with availability flags and modality dropout
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
TRAIN_TF = T.Compose([
    T.RandomResizedCrop(224, scale=(0.85, 1.0)),
    T.ColorJitter(0.05, 0.05, 0.05),
    T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
EVAL_TF = T.Compose([
    T.Resize(232), T.CenterCrop(224),
    T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

class MMDataset(Dataset):
    def __init__(self, samples, vocab, training=False, feat_dim=400,
                 modality_dropout=0.0, forced_drop=None):
        self.samples = samples
        self.vocab = vocab
        self.training = training
        self.feat_dim = feat_dim
        self.p_drop = modality_dropout
        self.forced_drop = forced_drop or set()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        if s["tabular"] is not None:
            t = torch.from_numpy(np.asarray(s["tabular"], dtype=np.float32))
            t_av = True
        else:
            t = torch.zeros(self.feat_dim)
            t_av = False
        if s["image"] is not None:
            try:
                with Image.open(s["image"]) as im_file:
                    im_rgb = im_file.convert("RGB")
                im = TRAIN_TF(im_rgb) if self.training else EVAL_TF(im_rgb)
                i_av = True
            except Exception:
                im = torch.zeros(3, 224, 224)
                i_av = False
        else:
            im = torch.zeros(3, 224, 224)
            i_av = False
        if s["sequence"]:
            ids = [self.vocab.get(tok, 1) for tok in s["sequence"].split()[:cfg.MAX_SEQ_LEN]]
            ids = ids + [0] * (cfg.MAX_SEQ_LEN - len(ids))
            sq = torch.tensor(ids, dtype=torch.long)
            s_av = True
        else:
            sq = torch.zeros(cfg.MAX_SEQ_LEN, dtype=torch.long)
            s_av = False
        if self.training and self.p_drop > 0:
            if t_av and random.random() < self.p_drop:
                t = torch.zeros_like(t); t_av = False
            if i_av and random.random() < self.p_drop:
                im = torch.zeros_like(im); i_av = False
            if s_av and random.random() < self.p_drop:
                sq = torch.zeros_like(sq); s_av = False
        if "tabular" in self.forced_drop:
            t = torch.zeros_like(t); t_av = False
        if "image" in self.forced_drop:
            im = torch.zeros_like(im); i_av = False
        if "sequence" in self.forced_drop:
            sq = torch.zeros_like(sq); s_av = False
        return {"tabular": t, "image": im, "sequence": sq,
                "label": torch.tensor(s["label"], dtype=torch.long),
                "t_av": torch.tensor(float(t_av)),
                "i_av": torch.tensor(float(i_av)),
                "s_av": torch.tensor(float(s_av))}

def make_loader(samples, training, forced_drop=None, batch_size=None):
    ds = MMDataset(samples, VOCAB, training=training, feat_dim=FEAT_DIM,
                   modality_dropout=cfg.MODALITY_DROPOUT if training else 0.0,
                   forced_drop=forced_drop)
    return DataLoader(ds, batch_size=batch_size or cfg.BATCH_SIZE,
                      shuffle=training, num_workers=2, pin_memory=True,
                      drop_last=training and len(ds) > 10)

# %% Model definitions: three distinct encoders + fusion
class StaticBranch(nn.Module):
    def __init__(self, in_dim, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(cfg.DROPOUT),
            nn.Linear(256, cfg.EMBED_DIM), nn.ReLU())

    def forward(self, x, av):
        return self.net(x) * av.unsqueeze(1).float()

class ImageBranch(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from torchvision.models import efficientnet_b0
        try:
            m = efficientnet_b0(weights="IMAGENET1K_V1")
        except Exception:
            try:
                m = efficientnet_b0(weights="DEFAULT")
            except Exception:
                m = efficientnet_b0()
        self.backbone = m.features
        self.proj = nn.Sequential(
            nn.Linear(1280, 256), nn.ReLU(), nn.Dropout(cfg.DROPOUT),
            nn.Linear(256, cfg.EMBED_DIM))

    def forward(self, x, av):
        feats = self.backbone(x).mean(dim=[2, 3])
        return self.proj(feats) * av.unsqueeze(1).float()

class SequenceBranch(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, cfg.EMBED_DIM, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, cfg.MAX_SEQ_LEN, cfg.EMBED_DIM))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.EMBED_DIM, nhead=4, dim_feedforward=256,
            dropout=cfg.DROPOUT, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.proj = nn.Linear(cfg.EMBED_DIM, cfg.EMBED_DIM)

    def forward(self, ids, av):
        h = self.embed(ids) + self.pos[:, :ids.size(1)]
        h = self.encoder(h)
        mask = (ids != 0).unsqueeze(2).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        e = F.relu(self.proj(pooled))
        return e * av.unsqueeze(1).float()

def make_head(in_dim, cfg):
    return nn.Sequential(
        nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(cfg.DROPOUT),
        nn.Linear(128, NUM_CLASSES))

class UnimodalModel(nn.Module):
    def __init__(self, branch, modality, cfg):
        super().__init__()
        self.branch = branch
        self.modality = modality
        self.head = make_head(cfg.EMBED_DIM, cfg)

    def forward(self, b):
        if self.modality == "tabular":
            e = self.branch(b["tabular"], b["t_av"] > 0.5)
        elif self.modality == "image":
            e = self.branch(b["image"], b["i_av"] > 0.5)
        else:
            e = self.branch(b["sequence"], b["s_av"] > 0.5)
        return self.head(e)

class MAMC(nn.Module):
    def __init__(self, feat_dim, vocab_size, cfg):
        super().__init__()
        self.static = StaticBranch(feat_dim, cfg)
        self.image = ImageBranch(cfg)
        self.seq = SequenceBranch(vocab_size, cfg)
        self.gate = nn.Parameter(torch.zeros(3))
        self.head = make_head(3 * cfg.EMBED_DIM, cfg)

    def forward(self, b):
        tav, iav, sav = b["t_av"] > 0.5, b["i_av"] > 0.5, b["s_av"] > 0.5
        embs = [self.static(b["tabular"], tav),
                self.image(b["image"], iav),
                self.seq(b["sequence"], sav)]
        avail = torch.stack([tav, iav, sav], dim=1).float()
        g = torch.softmax(self.gate, dim=0).unsqueeze(0).expand(avail.size(0), 3)
        g = g * avail
        g = g / g.sum(1, keepdim=True).clamp(min=1e-8)
        fused = torch.cat([embs[j] * g[:, j:j + 1] for j in range(3)], dim=1)
        return self.head(fused)

# %% Loss, optimizer, training and evaluation utilities
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        if weight is not None:
            self.register_buffer("w", weight)
        else:
            self.w = None

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w, reduction="none")
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()

criterion = FocalLoss(cfg.FOCAL_GAMMA, class_weights.to(device)).to(device)
use_amp = device.type == "cuda"
try:
    scaler_factory = lambda: torch.amp.GradScaler("cuda", enabled=use_amp)
except Exception:
    scaler_factory = lambda: torch.cuda.amp.GradScaler(enabled=use_amp)

def to_device(batch):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

def run_epoch(model, loader, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    for batch in loader:
        batch = to_device(batch)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch)
            loss = criterion(logits, batch["label"])
        if training:
            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        total += loss.item()
        n += 1
    return total / max(n, 1)

@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        batch = to_device(batch)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch)
        ps.extend(logits.argmax(1).tolist())
        ys.extend(batch["label"].tolist())
    return np.array(ys), np.array(ps)

def report_metrics(ys, ps, title=""):
    mf1 = f1_score(ys, ps, average="macro")
    print("[%s] macro-F1 = %.4f" % (title, mf1))
    print(classification_report(ys, ps, target_names=CLASS_NAMES,
                                digits=3, zero_division=0))
    return {"macro_f1": float(mf1),
            "confusion": confusion_matrix(
                ys, ps, labels=list(range(NUM_CLASSES))).tolist()}

def fit(model, name, train_samples, val_samples, epochs, lr_head,
         lr_backbone=None):
    tr = make_loader(train_samples, True)
    va = make_loader(val_samples, False)
    bb_params = [p for n, p in model.named_parameters() if "backbone" in n]
    head_params = [p for n, p in model.named_parameters() if "backbone" not in n]
    groups = [{"params": head_params, "lr": lr_head}]
    if bb_params and lr_backbone:
        groups.append({"params": bb_params, "lr": lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.WEIGHT_DECAY)
    scaler = scaler_factory()
    best, wait = -1.0, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss = run_epoch(model, tr, opt, scaler)
        ys, ps = predict(model, va)
        vf1 = f1_score(ys, ps, average="macro")
        print("%s epoch %d/%d | loss %.4f | val macro-F1 %.4f | %.0fs" %
              (name, ep, epochs, tr_loss, vf1, time.time() - t0))
        if vf1 > best:
            best, wait = vf1, 0
            torch.save(model.state_dict(),
                       os.path.join(OUT_DIR, "models", name + ".pt"))
        else:
            wait += 1
            if wait >= cfg.PATIENCE:
                print("%s: early stop (no val improvement)" % name)
                break
    # restore best weights
    best_path = os.path.join(OUT_DIR, "models", name + ".pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    return best

# %% Train the three unimodal baselines
def filter_avail(samples, key):
    return [s for s in samples if s[key] is not None]

print("=" * 60)
print("BASELINE 1/3: static (tabular) branch")
static_branch = StaticBranch(FEAT_DIM, cfg).to(device)
static_model = UnimodalModel(static_branch, "tabular", cfg).to(device)
fit(static_model, "static_only",
    filter_avail(train_samples, "tabular"),
    filter_avail(val_samples, "tabular"),
    cfg.EPOCHS_STATIC, cfg.LR_HEAD)
te_tab = filter_avail(SPLITS["test"], "tabular")
ys, ps = predict(static_model, make_loader(te_tab, False))
RESULTS = {}
RESULTS["static_only"] = report_metrics(ys, ps, "static-only @ test(tabular)")

print("=" * 60)
print("BASELINE 2/3: image (DEX) branch")
image_branch = ImageBranch(cfg).to(device)
image_model = UnimodalModel(image_branch, "image", cfg).to(device)
fit(image_model, "image_only",
    filter_avail(train_samples, "image"),
    filter_avail(val_samples, "image"),
    cfg.EPOCHS_IMAGE, cfg.LR_HEAD, lr_backbone=cfg.LR_BACKBONE)
te_img = filter_avail(SPLITS["test"], "image")
ys, ps = predict(image_model, make_loader(te_img, False))
RESULTS["image_only"] = report_metrics(ys, ps, "image-only @ test(image)")

print("=" * 60)
print("BASELINE 3/3: sequence (API-call) branch")
seq_branch = SequenceBranch(len(VOCAB), cfg).to(device)
seq_model = UnimodalModel(seq_branch, "sequence", cfg).to(device)
fit(seq_model, "seq_only",
    filter_avail(train_samples, "sequence"),
    filter_avail(val_samples, "sequence"),
    cfg.EPOCHS_SEQ, cfg.LR_HEAD)
te_seq = filter_avail(SPLITS["test"], "sequence")
ys, ps = predict(seq_model, make_loader(te_seq, False))
RESULTS["seq_only"] = report_metrics(ys, ps, "seq-only @ test(sequence)")

# %% Assemble MAMC, load pretrained branches, fine-tune end-to-end
mamc = MAMC(FEAT_DIM, len(VOCAB), cfg).to(device)

def load_branch_into(target_branch, run_name):
    path = os.path.join(OUT_DIR, "models", run_name + ".pt")
    if not os.path.exists(path):
        print("no saved weights for", run_name, "- training from scratch")
        return False
    sd = torch.load(path, map_location=device)
    branch_sd = {k[len("branch."):]: v for k, v in sd.items() if k.startswith("branch.")}
    target_branch.load_state_dict(branch_sd)
    return True

print("loading pretrained branches into MAMC ...")
load_branch_into(mamc.static, "static_only")
load_branch_into(mamc.image, "image_only")
load_branch_into(mamc.seq, "seq_only")

print("=" * 60)
print("FUSION: fine-tune full MAMC end-to-end")
fit(mamc, "mamc_fused", train_samples, val_samples,
    cfg.EPOCHS_FUSION, cfg.LR_HEAD, lr_backbone=cfg.LR_BACKBONE)
ys, ps = predict(mamc, make_loader(SPLITS["test"], False))
RESULTS["fused"] = report_metrics(ys, ps, "fused MAMC @ test(full)")

# %% Experiment E1: unimodal vs multimodal
print("=" * 60)
print("EXPERIMENT 1: unimodal vs multimodal (macro-F1 on the test split)")
e1 = {"static-only": RESULTS["static_only"]["macro_f1"],
      "image-only": RESULTS["image_only"]["macro_f1"],
      "sequence-only": RESULTS["seq_only"]["macro_f1"],
      "FUSED MAMC": RESULTS["fused"]["macro_f1"]}
e1_df = pd.DataFrame({"macro_F1": e1})
print(e1_df.round(4).to_string())
for k in ["static-only", "image-only", "sequence-only"]:
    print("fusion gain over %-13s: %+.4f" % (k, e1["FUSED MAMC"] - e1[k]))
# Fused model evaluated on each unimodal subset (fair paired comparison)
for key, subset, name in [("tabular", te_tab, "tabular-subset"),
                          ("image", te_img, "image-subset"),
                          ("sequence", te_seq, "sequence-subset")]:
    ys, ps = predict(mamc, make_loader(subset, False))
    mf1 = f1_score(ys, ps, average="macro")
    print("fused MAMC on %-17s: %.4f" % (name, mf1))
    RESULTS["fused_on_" + name] = {"macro_f1": float(mf1)}

# %% Experiment E2: missing-modality robustness
print("=" * 60)
print("EXPERIMENT 2: drop one modality at inference (fused MAMC)")
e2 = {}
for drop in ["tabular", "image", "sequence"]:
    loader = make_loader(SPLITS["test"], False, forced_drop={drop})
    ys, ps = predict(mamc, loader)
    mf1 = f1_score(ys, ps, average="macro")
    e2["drop_" + drop] = float(mf1)
    print("drop %-9s -> macro-F1 %.4f (degradation %+.4f)" %
          (drop, mf1, mf1 - RESULTS["fused"]["macro_f1"]))
    RESULTS["e2_drop_" + drop] = {"macro_f1": float(mf1)}

# %% Experiment E3: adversarial and obfuscation robustness
print("=" * 60)
print("EXPERIMENT 3: robustness on adv / obfus splits")
if ROBUSTNESS_VALID:
    for split in ["adv", "obfus"]:
        ys, ps = predict(mamc, make_loader(SPLITS[split], False))
        res = report_metrics(ys, ps, "fused MAMC @ " + split)
        RESULTS["fused_" + split] = res
        print("degradation vs clean test: %+.4f" %
              (res["macro_f1"] - RESULTS["fused"]["macro_f1"]))
else:
    print("SKIPPED: train shares app hashes with adv/obfus (leakage).")
    print("Robustness evaluation is INVALID until the data is re-split by hash.")

# %% Summary, confusion matrix, and saved outputs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

print("=" * 60)
print("FINAL SUMMARY")
summary = {k: round(v["macro_f1"], 4) if isinstance(v, dict) and "macro_f1" in v else v
           for k, v in RESULTS.items()}
for k, v in summary.items():
    print("%-28s %s" % (k, v))

with open(os.path.join(OUT_DIR, "results_summary.json"), "w") as fh:
    json.dump(RESULTS, fh, indent=2)
print("results saved to", os.path.join(OUT_DIR, "results_summary.json"))

cm = np.array(RESULTS["fused"]["confusion"])
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
ax.set_yticklabels(CLASS_NAMES)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_ylabel("true"); ax.set_xlabel("predicted")
ax.set_title("Fused MAMC - confusion matrix (test)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "confusion_matrix_fused.png"), dpi=130)
print("confusion matrix saved to", os.path.join(OUT_DIR, "confusion_matrix_fused.png"))
print("model weights saved under:", os.path.join(OUT_DIR, "models"))
print("DONE.")
