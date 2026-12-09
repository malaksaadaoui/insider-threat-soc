import numpy as np
from features import BINARY_FEATURES, CYCLIC_FEATURES

PAD, UNK = 0, 1 
# Winsorization quantiles: 0.1% and 99.9% of the log-transformed training data.                        
WINSOR_Q = (0.001, 0.999)                         
CAT_FEATURES = {"activity_id": "activity", "ext_id": "ext", "path_shape_id": "path_shape"}  
LOG_FEATURES = {"gap_prev_log1p": "gap_prev_s", "events_so_far_log1p": "events_so_far_in_day",
                "t_since_day_first_log1p": "t_since_day_first_s"}              

def fit_vocabularies(train):
    """It prepares the encoding, by createing the dictionary does not replace the values"""
    vocabs = {}
    for src in CAT_FEATURES.values():
        vocabs[src] = {v: i + 2 for i, v in enumerate(sorted(train[src].dropna().unique()))}
    return vocabs


def fit_scaler(train):
    """ scaling the three log features """
    scaler = {}
    for name, src in LOG_FEATURES.items():
        rows = train[train["has_previous_user_event"] == 1] if src == "gap_prev_s" else train
        x = np.log1p(rows[src].to_numpy())
        lo, hi = (float(q) for q in np.quantile(x, WINSOR_Q))
        xc = np.clip(x, lo, hi)
        scaler[name] = dict(source=src, lo=lo, hi=hi, mean=float(xc.mean()), std=max(float(xc.std()), 1e-6))
    return scaler

def encode(df, vocabs, scaler):
    """-> encoding and replaceing each event's categories with those IDs"""
    cat = np.column_stack([df[src].map(vocabs[src]).fillna(UNK).astype(np.int16).to_numpy() for src in CAT_FEATURES.values()])
    z = []
    for sc in scaler.values():
        x = (np.clip(np.log1p(df[sc["source"]].to_numpy()), sc["lo"], sc["hi"]) - sc["mean"]) / sc["std"]
        z.append(np.nan_to_num(x, nan=0.0))                      
    flags = [df[c].fillna(0).to_numpy(dtype=np.int8) for c in BINARY_FEATURES]            
    num = np.column_stack(z + [df[c].to_numpy() for c in CYCLIC_FEATURES] + flags).astype(np.float32)
    return cat, num, list(scaler) + CYCLIC_FEATURES + BINARY_FEATURES

# what is stored in artifacts/preprocessing_config.json
def vocab_file(src, vocab):
    return {"pad": PAD, "unk": UNK, "fitted_on": "train split only", "vocab": vocab}

def scaler_file(scaler):
    return {"winsor_quantiles": WINSOR_Q, "fitted_on": "train split only", "features": scaler}