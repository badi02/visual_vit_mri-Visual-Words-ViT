"""Dataset discovery, MRI preprocessing, near-duplicate removal and caching.

Preprocessing pipeline (prep = crop_clahe):
  grayscale -> Otsu brain crop -> pad to square -> resize -> robust percentile rescale (foreground only) -> CLAHE
Leakage control:
  64-bit difference-hash (dHash) of the cropped image; test / external images whose Hamming distance to any
  training-pool image is <= HAM_T are dropped (Kaggle brain-MRI sets overlap heavily and carry no patient IDs).
"""
import os
import numpy as np
import pandas as pd
import cv2
from joblib import Parallel, delayed
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split

from . import config as cfgmod
from .config import CLASSES, RT

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
DEDUP, HAM_T = True, 4


# ----------------------------------------------------------------------------- discovery
def norm_label(folder):
    f = folder.lower()
    if "glioma" in f: return "glioma"
    if "menin" in f: return "meningioma"
    if "pituit" in f: return "pituitary"
    if f in ("yes", "y", "tumor", "tumour"): return "tumor"
    if f.startswith("no") or f in ("normal", "healthy"): return "notumor"
    return None


def find_root(slug, base="/kaggle/input", maxdepth=4):
    """Directory whose basename == slug (exact match: 'brain-tumor-detection' must not match 'brain-mri-images-for-brain-tumor-detection')."""
    for dp, dn, _ in os.walk(base):
        if dp[len(base):].count(os.sep) >= maxdepth:
            dn[:] = []; continue
        if os.path.basename(dp).lower() == slug:
            return dp
    return None


def scan(root):
    """-> DataFrame(path,label,split). Label comes from the immediate parent folder name."""
    rows = []
    for dp, _, fs in os.walk(root):
        lab = norm_label(os.path.basename(dp))
        if lab is None: continue
        parts = [p.lower() for p in dp[len(root):].split(os.sep)]
        sp = "train" if any(p.startswith("train") for p in parts) else "test" if any(p.startswith("test") for p in parts) else "all"
        rows += [(os.path.join(dp, f), lab, sp) for f in fs if f.lower().endswith(IMG_EXT)]
    return pd.DataFrame(rows, columns=["path", "label", "split"])


def describe_inputs():
    """Print what was found for the source and every external dataset (call this first)."""
    root = find_root(cfgmod.SOURCE["slug"])
    print("source:", root)
    if root: print(scan(root).groupby(["split", "label"]).size().unstack(fill_value=0))
    for e in cfgmod.EXTERNALS:
        r = e.get("path") or find_root(e["slug"])
        print(e["name"], "->", r, "" if r is None else dict(scan(r).label.value_counts()))


# ----------------------------------------------------------------------------- preprocessing
def _square(im):
    h, w = im.shape; s = max(h, w); t, l = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(im, t, s - h - t, l, s - w - l, cv2.BORDER_CONSTANT, value=0)


def _crop(g):
    b = cv2.GaussianBlur(g, (5, 5), 0)
    _, th = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.dilate(cv2.erode(th, None, iterations=2), None, iterations=2)
    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return g
    x, y, w, h = cv2.boundingRect(max(cs, key=cv2.contourArea))
    return g[y:y + h, x:x + w] if w * h > 0.2 * g.size else g


def _dhash(sq):
    sm = cv2.resize(sq, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return np.uint64(int.from_bytes(np.packbits((sm[:, 1:] > sm[:, :-1]).flatten()).tobytes(), "big"))


def load_one(path, S, prep):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None: return np.zeros((S, S), np.uint8), np.uint64(0)
    c = _square(_crop(g))
    h = _dhash(cv2.resize(c, (64, 64), interpolation=cv2.INTER_AREA))
    im = cv2.resize(_square(g) if prep == "raw" else c, (S, S), interpolation=cv2.INTER_AREA)
    if prep != "raw":
        fg = im[im > 0]
        if fg.size > 100:
            lo, hi = np.percentile(fg, (1, 99.5))
            im = (np.clip((im.astype(np.float32) - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
        if prep == "crop_clahe":
            im = cv2.createCLAHE(2.0, (8, 8)).apply(im)
    return im, h


def load_set(paths, S, prep, tag):
    f = f"{RT.out}/cache/{tag}_{len(paths)}_{S}_{prep}.npz"
    if os.path.exists(f):
        z = np.load(f); return z["X"], z["H"]
    out = Parallel(n_jobs=-1)(delayed(load_one)(p, S, prep) for p in tqdm(paths, desc=tag))
    X = np.stack([o[0] for o in out]); H = np.array([o[1] for o in out], dtype=np.uint64)
    os.makedirs(os.path.dirname(f), exist_ok=True); np.savez(f, X=X, H=H)
    return X, H


# ----------------------------------------------------------------------------- near-duplicate detection
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def min_hamming(a, b, chunk=256):
    """For every hash in a: minimum Hamming distance to any hash in b."""
    out = np.empty(len(a), np.int32)
    for i in range(0, len(a), chunk):
        x = np.ascontiguousarray(np.bitwise_xor(a[i:i + chunk, None], b[None, :]))
        out[i:i + chunk] = _POP[x.view(np.uint8)].reshape(x.shape + (8,)).sum(-1).min(1)
    return out


# ----------------------------------------------------------------------------- assembling the benchmark
_DATA = {}


def get_data(prep, S):
    """Returns dict(tr=(X,y), te=(X,y), ext={name:(X,y,kind)}, report={...}); X uint8 (N,S,S) torch tensors."""
    import torch
    key = (prep, S)
    if key in _DATA: return _DATA[key]
    root = find_root(cfgmod.SOURCE["slug"])
    assert root, "attach the source dataset (Add Data) or fix config.SOURCE['slug']"
    sdf = scan(root)
    tr, te = sdf[sdf.split == "train"], sdf[sdf.split == "test"]
    if len(tr) == 0 or len(te) == 0:
        tr, te = train_test_split(sdf, test_size=0.2, stratify=sdf.label, random_state=0)
    Xtr, Htr = load_set(tr.path.tolist(), S, prep, "src_tr")
    Xte, Hte = load_set(te.path.tolist(), S, prep, "src_te")
    ytr, yte = tr.label.map(CLASSES.index).values, te.label.map(CLASSES.index).values
    rep = {}
    if DEDUP:
        k = min_hamming(Hte, Htr) > HAM_T
        rep["src_test_removed"] = int((~k).sum()); Xte, yte, Hte = Xte[k], yte[k], Hte[k]
    allH = np.concatenate([Htr, Hte]); ext = {}
    for e in cfgmod.EXTERNALS:
        r = e.get("path") or find_root(e["slug"])
        if r is None:
            print("skip (not attached):", e["name"]); continue
        df = scan(r)
        if e["kind"] == "multi":
            df = df[df.label.isin(CLASSES)]; y = df.label.map(CLASSES.index).values
        else:
            y = (df.label != "notumor").astype(int).values
        X, H = load_set(df.path.tolist(), S, prep, e["name"])
        k = min_hamming(H, allH) > HAM_T if DEDUP else np.ones(len(H), bool)
        rep[e["name"] + "_removed"] = int((~k).sum()); rep[e["name"] + "_kept"] = int(k.sum())
        ext[e["name"]] = (torch.from_numpy(X[k]), torch.from_numpy(y[k]), e["kind"])
    D = dict(tr=(torch.from_numpy(Xtr), torch.from_numpy(ytr)), te=(torch.from_numpy(Xte), torch.from_numpy(yte)), ext=ext, report=rep)
    print("dedup report:", rep)
    _DATA[key] = D
    return D
