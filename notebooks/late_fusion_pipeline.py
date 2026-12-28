# %% [markdown]
# # Late Fusion Multimodal Android Malware Classifier
#
# Dataset: haotienducanh/multimodal-cic-andmal2020
#
# Late fusion: each branch (static MLP, image EfficientNet-B0, sequence
# Transformer) is trained independently and makes its own probability
# prediction. The three probability vectors are combined via a learned
# weighted average into the final prediction.
#
# Set QUICK_TEST = True for a fast smoke run before spending GPU hours.

# %% Setup
import os, sys, json, random, time, warnings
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
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())

@dataclass
class Config:
    SEED: int = 42
    QUICK_TEST: bool = False
    BATCH_SIZE: int = 32
    EPOCHS_STATIC: int = 25
    EPOCHS_IMAGE: int = 10
    EPOCHS_SEQ: int = 10
    EPOCHS_FUSION: int = 10
    LR_HEAD: float = 1e-3
    LR_BACKBONE: float = 1e-4
    WEIGHT_DECAY: float = 1e-4
    EMBED_DIM: int = 128
    MAX_SEQ_LEN: int = 512
    MAX_VOCAB: int = 10000
    DROPOUT: float = 0.3
    FOCAL_GAMMA: float = 2.0
    VAL_RATIO: float = 0.1
    PATIENCE: int = 4
    NUM_CLASSES: int = 5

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
    "data", "../data",
]
BASE_DIR = next((p for p in CANDIDATES if os.path.isdir(os.path.join(p, "Tabular"))), None)
if BASE_DIR is None and os.path.isdir("/kaggle/input"):
    import glob
    hits = glob.glob("/kaggle/input/**/Tabular", recursive=True)
    if hits:
        BASE_DIR = os.path.dirname(sorted(hits)[0])
assert BASE_DIR is not None, "Dataset not found."
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)
print("BASE_DIR:", BASE_DIR)

CLASS_NAMES = ["adware", "banking", "benign", "riskware", "sms"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_CLASSES = 5

# %% Data loading
def load_labels():
    with open(os.path.join(BASE_DIR, "hash_to_class.json")) as fh:
        raw = json.load(fh)
    return {h: CLASS_TO_IDX[c] for h, c in raw.items() if c in CLASS_TO_IDX}

def load_tabular(split):
    df = pd.read_csv(os.path.join(BASE_DIR, "Tabular", split + "-tabular.csv"))
    drop_cols = ["apk_name"] + (["Class"] if "Class" in df.columns else [])
    feats = df.drop(columns=drop_cols).fillna(0.0).astype("float32")
    hashes = [str(h) for h in df["apk_name"].tolist()]
    return dict(zip(hashes, feats.to_numpy())), feats.shape[1]

def load_sequences(split):
    with open(os.path.join(BASE_DIR, "Sequence", split + "-sequence.json")) as fh:
        obj = json.load(fh)
    gml = obj.get("GMLnames", {}); lab = obj.get("Label", {})
    return {str(gml[i]): lab[i] for i in gml if i in lab and isinstance(lab[i], str) and lab[i].strip()}

def load_image_index(split):
    index = {}
    base = os.path.join(BASE_DIR, "Image", split)
    if not os.path.isdir(base): return index
    for cls in os.listdir(base):
        d = os.path.join(base, cls)
        if not os.path.isdir(d): continue
        for fn in os.listdir(d):
            if fn.endswith(".png"): index[fn[:-4]] = os.path.join(d, fn)
    return index

LABELS = load_labels()
SPLITS = {}
FEAT_DIM = None
for split in ["train", "test", "adv", "obfus"]:
    tab, fd = load_tabular(split)
    seq = load_sequences(split)
    img = load_image_index(split)
    if FEAT_DIM is None: FEAT_DIM = fd
    hashes = (set(tab) | set(seq) | set(img)) & set(LABELS)
    samples = [{"hash": h, "label": LABELS[h],
                "tabular": tab.get(h), "sequence": seq.get(h), "image": img.get(h)}
               for h in hashes]
    SPLITS[split] = samples
    print("%s: %d apps | tab %d | seq %d | img %d" % (
        split, len(samples),
        sum(s["tabular"] is not None for s in samples),
        sum(s["sequence"] is not None for s in samples),
        sum(s["image"] is not None for s in samples)))
print("feature dim:", FEAT_DIM)

# %% Leakage check
tr_h = set(s["hash"] for s in SPLITS["train"])
te_h = set(s["hash"] for s in SPLITS["test"])
assert not (tr_h & te_h), "train/test overlap detected"
ROB_VALID = all(not (tr_h & set(s["hash"] for s in SPLITS[k])) for k in ["adv","obfus"])
print("leakage check: train/test OK | robustness valid:", ROB_VALID)

def stratified_split(samples, val_ratio, seed):
    by_cls = defaultdict(list)
    for s in samples: by_cls[s["label"]].append(s)
    rng = random.Random(seed); tr, va = [], []
    for cls in sorted(by_cls):
        lst = list(by_cls[cls]); rng.shuffle(lst)
        k = max(1, int(len(lst)*val_ratio)); va.extend(lst[:k]); tr.extend(lst[k:])
    return tr, va

train_samples, val_samples = stratified_split(SPLITS["train"], cfg.VAL_RATIO, cfg.SEED)

if cfg.QUICK_TEST:
    def sub(s, n):
        by_cls = defaultdict(list)
        for x in s: by_cls[x["label"]].append(x)
        rng = random.Random(42); out = []
        for c in sorted(by_cls): lst = list(by_cls[c]); rng.shuffle(lst); out.extend(lst[:n])
        return out
    train_samples = sub(train_samples, 100); val_samples = sub(val_samples, 30)
    for k in ["test","adv","obfus"]: SPLITS[k] = sub(SPLITS[k], 50)
    print("QUICK_TEST: subsampled")

cnt = Counter(s["label"] for s in train_samples)
total = sum(cnt.values())
class_weights = torch.tensor(
    [total/(NUM_CLASSES*cnt.get(i,1)) for i in range(NUM_CLASSES)], dtype=torch.float32)
class_weights = class_weights / class_weights.mean()
print("class weights:", [round(x,3) for x in class_weights.tolist()])

# %% Vocabulary
train_seqs = [s["sequence"] for s in train_samples if s["sequence"]]
def build_vocab(seqs, max_size):
    c = Counter()
    for s in seqs: c.update(s.split())
    v = {"<PAD>": 0, "<UNK>": 1}
    for tok, _ in c.most_common(max_size-2): v[tok] = len(v)
    return v
VOCAB = build_vocab(train_seqs, cfg.MAX_VOCAB)
print("vocab size:", len(VOCAB))

# %% Dataset
IMAGENET_MEAN = [0.485, 0.456, 0.406]; IMAGENET_STD = [0.229, 0.224, 0.225]
TRAIN_TF = T.Compose([T.RandomResizedCrop(224,scale=(0.85,1.0)),
    T.ColorJitter(0.05,0.05,0.05), T.ToTensor(), T.Normalize(IMAGENET_MEAN,IMAGENET_STD)])
EVAL_TF = T.Compose([T.Resize(232), T.CenterCrop(224),
    T.ToTensor(), T.Normalize(IMAGENET_MEAN,IMAGENET_STD)])

class MMDataset(Dataset):
    def __init__(self, samples, vocab, training=False, feat_dim=400):
        self.samples=samples; self.vocab=vocab; self.training=training; self.feat_dim=feat_dim
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        s = self.samples[i]
        t = torch.from_numpy(np.asarray(s["tabular"],dtype=np.float32)) if s["tabular"] is not None else torch.zeros(self.feat_dim)
        t_av = s["tabular"] is not None
        if s["image"]:
            try:
                with Image.open(s["image"]) as f: im = (TRAIN_TF if self.training else EVAL_TF)(f.convert("RGB"))
                i_av = True
            except: im=torch.zeros(3,224,224); i_av=False
        else: im=torch.zeros(3,224,224); i_av=False
        if s["sequence"]:
            ids=[self.vocab.get(tok,1) for tok in s["sequence"].split()[:cfg.MAX_SEQ_LEN]]
            ids=ids+[0]*(cfg.MAX_SEQ_LEN-len(ids)); sq=torch.tensor(ids,dtype=torch.long); s_av=True
        else: sq=torch.zeros(cfg.MAX_SEQ_LEN,dtype=torch.long); s_av=False
        return {"tabular":t,"image":im,"sequence":sq,
                "label":torch.tensor(s["label"],dtype=torch.long),
                "t_av":torch.tensor(float(t_av)),"i_av":torch.tensor(float(i_av)),"s_av":torch.tensor(float(s_av))}

def make_loader(samples, training, bs=None):
    return DataLoader(MMDataset(samples,VOCAB,training,FEAT_DIM),
        batch_size=bs or cfg.BATCH_SIZE, shuffle=training,
        num_workers=2, pin_memory=True, drop_last=training and len(samples)>10)

# %% Model definitions
class StaticBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEAT_DIM,256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(cfg.DROPOUT), nn.Linear(256,cfg.EMBED_DIM), nn.ReLU())
    def forward(self, x, av): return self.net(x) * av.unsqueeze(1)

class ImageBranch(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import efficientnet_b0
        try: m = efficientnet_b0(weights="IMAGENET1K_V1")
        except: m = efficientnet_b0()
        self.backbone = m.features
        self.proj = nn.Sequential(nn.Linear(1280,256),nn.ReLU(),nn.Dropout(cfg.DROPOUT),nn.Linear(256,cfg.EMBED_DIM))
    def forward(self, x, av): return self.proj(self.backbone(x).mean(dim=[2,3])) * av.unsqueeze(1)

class SequenceBranch(nn.Module):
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

def make_head(): return nn.Sequential(nn.Linear(cfg.EMBED_DIM,128),nn.ReLU(),nn.Dropout(cfg.DROPOUT),nn.Linear(128,NUM_CLASSES))

class UnimodalModel(nn.Module):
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
    Late fusion: three independently-trained models each produce a probability
    vector. A learned weight (softmax-normalized, one per branch) combines
    the three probability vectors into the final prediction.
    """
    def __init__(self, static_model, image_model, seq_model):
        super().__init__()
        self.static = static_model
        self.image  = image_model
        self.seq    = seq_model
        # Learned scalar weight per branch (initialized equal)
        self.log_weights = nn.Parameter(torch.zeros(3))

    def forward(self, b):
        with torch.no_grad():
            p_static = torch.softmax(self.static(b), dim=1)
            p_image  = torch.softmax(self.image(b),  dim=1)
            p_seq    = torch.softmax(self.seq(b),    dim=1)
        # Availability mask: if a modality is missing zero its contribution
        t_av = (b["t_av"] > 0.5).float().unsqueeze(1)
        i_av = (b["i_av"] > 0.5).float().unsqueeze(1)
        s_av = (b["s_av"] > 0.5).float().unsqueeze(1)
        avail = torch.stack([t_av, i_av, s_av], dim=2).squeeze(1)  # [batch, 3]
        w = torch.softmax(self.log_weights, dim=0).unsqueeze(0).expand(avail.size(0), 3)
        w = w * avail
        w = w / w.sum(1, keepdim=True).clamp(min=1e-8)
        # Weighted average of probability vectors
        p_fused = (w[:,0:1]*p_static + w[:,1:2]*p_image + w[:,2:3]*p_seq)
        # Return log-probs so we can use NLLLoss / treat as logits via log
        return torch.log(p_fused.clamp(min=1e-8))

# %% Training utilities
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__(); self.gamma=gamma
        if weight is not None: self.register_buffer("w", weight)
        else: self.w=None
    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w, reduction="none")
        return ((1.0-torch.exp(-ce))**self.gamma * ce).mean()

criterion = FocalLoss(cfg.FOCAL_GAMMA, class_weights.to(device))
use_amp = device.type == "cuda"

def to_dev(b): return {k: v.to(device, non_blocking=True) for k,v in b.items()}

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
    return total / max(n,1)

@torch.no_grad()
def predict(model, loader):
    model.eval(); ys, ps = [], []
    for b in loader:
        b = to_dev(b)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            ps.extend(model(b).argmax(1).tolist())
        ys.extend(b["label"].tolist())
    return np.array(ys), np.array(ps)

def report(ys, ps, title):
    mf1 = f1_score(ys, ps, average="macro")
    print("[%s] macro-F1=%.4f" % (title, mf1))
    print(classification_report(ys, ps, target_names=CLASS_NAMES, digits=3, zero_division=0))
    return {"macro_f1": float(mf1), "confusion": confusion_matrix(ys, ps, labels=list(range(NUM_CLASSES))).tolist()}

def fit(model, name, tr_s, va_s, epochs, lr, lr_bb=None):
    tr = make_loader(tr_s, True); va = make_loader(va_s, False)
    bb = [p for n,p in model.named_parameters() if "backbone" in n]
    hd = [p for n,p in model.named_parameters() if "backbone" not in n]
    groups = [{"params": hd, "lr": lr}]
    if bb and lr_bb: groups.append({"params": bb, "lr": lr_bb})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.WEIGHT_DECAY)
    try: scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except: scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best, wait = -1.0, 0
    for ep in range(1, epochs+1):
        t0 = time.time()
        tl = run_epoch(model, tr, opt, scaler)
        ys, ps = predict(model, va)
        vf1 = f1_score(ys, ps, average="macro")
        print("%s epoch %d/%d | loss %.4f | val-F1 %.4f | %.0fs" % (name,ep,epochs,tl,vf1,time.time()-t0))
        if vf1 > best:
            best, wait = vf1, 0
            torch.save(model.state_dict(), os.path.join(OUT_DIR,"models",name+".pt"))
        else:
            wait += 1
            if wait >= cfg.PATIENCE: print("early stop"); break
    model.load_state_dict(torch.load(os.path.join(OUT_DIR,"models",name+".pt"), map_location=device))
    return best

def avail(samples, key): return [s for s in samples if s[key] is not None]

# %% Train three unimodal branches independently
print("="*60); print("BRANCH 1/3: static MLP")
static_b = StaticBranch().to(device)
static_m = UnimodalModel(static_b, "tabular").to(device)
fit(static_m, "lf_static", avail(train_samples,"tabular"), avail(val_samples,"tabular"), cfg.EPOCHS_STATIC, cfg.LR_HEAD)

print("="*60); print("BRANCH 2/3: image EfficientNet-B0")
image_b = ImageBranch().to(device)
image_m = UnimodalModel(image_b, "image").to(device)
fit(image_m, "lf_image", avail(train_samples,"image"), avail(val_samples,"image"), cfg.EPOCHS_IMAGE, cfg.LR_HEAD, cfg.LR_BACKBONE)

print("="*60); print("BRANCH 3/3: sequence Transformer")
seq_b = SequenceBranch(len(VOCAB)).to(device)
seq_m = UnimodalModel(seq_b, "sequence").to(device)
fit(seq_m, "lf_seq", avail(train_samples,"sequence"), avail(val_samples,"sequence"), cfg.EPOCHS_SEQ, cfg.LR_HEAD)

# %% Freeze branch weights, train only the fusion weights
print("="*60); print("LATE FUSION: train only the branch weights (branches frozen)")
for m in [static_m, image_m, seq_m]:
    for p in m.parameters(): p.requires_grad = False

late_fusion = LateFusionModel(static_m, image_m, seq_m).to(device)

# Only the log_weights parameter is trainable
opt_lf = torch.optim.Adam([late_fusion.log_weights], lr=cfg.LR_HEAD)
best_lf, wait = -1.0, 0
tr_ldr = make_loader(train_samples, True)
va_ldr = make_loader(val_samples, False)
for ep in range(1, cfg.EPOCHS_FUSION+1):
    t0 = time.time()
    late_fusion.train()
    total, n = 0.0, 0
    for b in tr_ldr:
        b = to_dev(b)
        # NLLLoss because LateFusionModel returns log-probs
        loss = F.nll_loss(late_fusion(b), b["label"])
        opt_lf.zero_grad(set_to_none=True); loss.backward(); opt_lf.step()
        total += loss.item(); n += 1
    ys, ps = predict(late_fusion, va_ldr)
    vf1 = f1_score(ys, ps, average="macro")
    print("late_fusion epoch %d/%d | loss %.4f | val-F1 %.4f | %.0fs" % (ep,cfg.EPOCHS_FUSION,total/max(n,1),vf1,time.time()-t0))
    if vf1 > best_lf:
        best_lf = vf1
        # Save the full late fusion model (branches + weights)
        torch.save(late_fusion.state_dict(), os.path.join(OUT_DIR,"models","late_fusion.pt"))
        wait = 0
    else:
        wait += 1
        if wait >= cfg.PATIENCE: print("early stop"); break

late_fusion.load_state_dict(torch.load(os.path.join(OUT_DIR,"models","late_fusion.pt"), map_location=device))
w = torch.softmax(late_fusion.log_weights, dim=0).detach().cpu()
print("learned branch weights: static=%.3f image=%.3f seq=%.3f" % (w[0].item(), w[1].item(), w[2].item()))

# %% Evaluate
RESULTS = {}

ys, ps = predict(late_fusion, make_loader(SPLITS["test"], False))
RESULTS["late_fusion_test"] = report(ys, ps, "late_fusion @ test")

for split in ["adv", "obfus"]:
    if ROB_VALID:
        ys, ps = predict(late_fusion, make_loader(SPLITS[split], False))
        RESULTS["late_fusion_"+split] = report(ys, ps, "late_fusion @ "+split)
    else:
        print("SKIP %s: leakage detected" % split)

# %% Confusion matrix
cm = np.array(RESULTS["late_fusion_test"]["confusion"])
fig, ax = plt.subplots(figsize=(6,5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right"); ax.set_yticklabels(CLASS_NAMES)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(j, i, cm[i,j], ha="center", va="center",
                color="white" if cm[i,j]>cm.max()/2 else "black")
ax.set_ylabel("true"); ax.set_xlabel("predicted"); ax.set_title("Late Fusion - confusion matrix")
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR,"late_fusion_confusion.png"), dpi=130)
print("confusion matrix saved")

with open(os.path.join(OUT_DIR,"late_fusion_results.json"),"w") as fh:
    json.dump(RESULTS, fh, indent=2)

print("="*60)
print("SUMMARY")
for k,v in RESULTS.items():
    print("%-25s macro-F1 = %.4f" % (k, v["macro_f1"]))
print("model saved to:", os.path.join(OUT_DIR,"models","late_fusion.pt"))
print("DONE.")