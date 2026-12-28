"""
MAMC configuration dataclass.

All hyperparameters and paths are centralised here.  Serialise with
``cfg.to_json()`` and restore with ``Config.from_json(s)``.
"""

from dataclasses import dataclass, field, asdict
import json


@dataclass
class Config:
    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    BASE_DIR: str = "/kaggle/input/multimodal-cic-andmal2020"
    OUTPUT_DIR: str = "/kaggle/working/models"

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    DATASET_SLUG: str = "haotienducanh/multimodal-cic-andmal2020"
    DATASET_VERSION: str = "1"

    # ------------------------------------------------------------------
    # Reproducibility
    # ------------------------------------------------------------------
    SEED: int = 42

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    VAL_FRACTION: float = 0.2
    MAX_SEQ_LEN: int = 512
    MIN_TOKEN_FREQ: int = 2
    # Optional: limit dataset to N samples for debugging (0 = no limit)
    DEBUG_SUBSET: int = 0

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    BATCH_SIZE: int = 32
    ACCUM_STEPS: int = 2
    N_EPOCHS: int = 20
    LR_BACKBONE: float = 1e-4   # EfficientNet backbone
    LR_HEAD: float = 1e-3       # projection layers, MLP, Transformer, heads
    WEIGHT_DECAY: float = 1e-4

    # ------------------------------------------------------------------
    # Model — shared embedding dimension
    # ------------------------------------------------------------------
    EMBED_DIM: int = 128

    # Transformer (Sequence Branch)
    N_TRANSFORMER_LAYERS: int = 2
    TRANSFORMER_NHEAD: int = 4
    TRANSFORMER_FFN_DIM: int = 256
    TRANSFORMER_DROPOUT: float = 0.1

    # Use 1D-CNN fallback instead of Transformer for sequence branch
    USE_1DCNN: bool = False

    # Dropout for MLP layers and classifier heads
    DROPOUT: float = 0.3

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    FOCAL_GAMMA: float = 2.0
    BINARY_LOSS_LAMBDA: float = 0.3  # λ in L_total = L_focal + λ · L_binary

    # ------------------------------------------------------------------
    # Fusion
    # ------------------------------------------------------------------
    MODALITY_DROPOUT_PROB: float = 0.1
    USE_ATTENTION_GATING: bool = True

    # ------------------------------------------------------------------
    # Heads
    # ------------------------------------------------------------------
    USE_BINARY_HEAD: bool = True

    # ------------------------------------------------------------------
    # Classes
    # ------------------------------------------------------------------
    NUM_CLASSES: int = 5
    # Canonical ordering matches CLASS_NAMES index (0-indexed)
    CLASS_NAMES: tuple = ("adware", "banking", "benign", "riskware", "sms")

    # ------------------------------------------------------------------
    # Learning-rate scheduler
    # ------------------------------------------------------------------
    LR_PATIENCE: int = 3
    LR_FACTOR: float = 0.5

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------
    def to_json(self) -> str:
        """Serialise to a JSON string (all fields preserved)."""
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "Config":
        """Deserialise from a JSON string produced by ``to_json``."""
        data = json.loads(s)
        # ``CLASS_NAMES`` round-trips as a list; convert back to tuple.
        if "CLASS_NAMES" in data and isinstance(data["CLASS_NAMES"], list):
            data["CLASS_NAMES"] = tuple(data["CLASS_NAMES"])
        return cls(**data)
