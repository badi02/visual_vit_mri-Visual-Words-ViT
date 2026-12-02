"""Global configuration, constants and runtime state."""
import os
from dataclasses import dataclass

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
C = len(CLASSES)
NOTUMOR = CLASSES.index("notumor")

# Source dataset + external validation datasets (Kaggle slugs = folder names under /kaggle/input).
# Edit/extend these before calling data.get_data(); add path="/kaggle/input/..." to bypass discovery.
SOURCE = dict(name="nickparvar", slug="brain-tumor-mri-dataset")
EXTERNALS = [
    dict(name="sartaj_4c",    slug="brain-tumor-classification-mri",             kind="multi"),
    dict(name="br35h_bin",    slug="brain-tumor-detection",                      kind="binary"),
    dict(name="navoneel_bin", slug="brain-mri-images-for-brain-tumor-detection", kind="binary"),
]


@dataclass
class CFG:
    # geometry
    img: int = 224
    patch: int = 16
    stride: int = 16
    # transformer (identical for baseline and Visual ViT)
    dim: int = 256
    depth: int = 6
    heads: int = 8
    mlp: int = 512
    drop: float = 0.1
    # optimisation
    epochs: int = 30
    bs: int = 64
    lr: float = 5e-4
    wd: float = 0.05
    warmup: int = 3
    patience: int = 8
    ls: float = 0.1
    val_frac: float = 0.15
    seeds: tuple = (0, 1, 2)
    # data / imbalance / ablations
    prep: str = "crop_clahe"      # raw | crop | crop_clahe
    strategy: str = "wce"         # ce | wce | cb | sampler | focal | la
    train_frac: float = 1.0       # data-efficiency experiments
    imb: float = 0.0              # synthetic long-tail factor (0 = natural distribution)
    fuse: str = "words"           # words | add  (words + pixel-patch embedding)
    init: str = "random"          # random | centroid
    word_drop: float = 0.0        # random visual-word masking during training
    robust: bool = False          # run the corruption benchmark


class Runtime:
    device = "cpu"
    dev_type = "cpu"
    amp = False
    quick = False
    out = "./outputs"


RT = Runtime()


def init_runtime(out=None, quick=False):
    """Call once at the start of a notebook. Picks GPU if present and creates output folders."""
    import torch
    RT.device = "cuda" if torch.cuda.is_available() else "cpu"
    RT.dev_type = RT.device
    RT.amp = RT.device == "cuda"
    RT.quick = quick
    RT.out = out or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "./outputs")
    os.makedirs(f"{RT.out}/preds", exist_ok=True)
    os.makedirs(f"{RT.out}/cache", exist_ok=True)
    return RT
