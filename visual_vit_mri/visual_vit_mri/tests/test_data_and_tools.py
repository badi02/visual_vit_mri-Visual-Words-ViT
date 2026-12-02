"""CPU/no-torch tests: discovery, preprocessing, dedup, repo explorer. Run: python tests/test_data_and_tools.py"""
import os, sys, tempfile, types, subprocess
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# visual_vit.data imports torch only inside get_data(); stub it so get_data() can still be exercised here
try:
    import tqdm.auto
except ImportError:   # sandbox without tqdm; Kaggle has it
    t = types.ModuleType("tqdm"); ta = types.ModuleType("tqdm.auto"); ta.tqdm = lambda it, **k: it; t.auto = ta
    sys.modules["tqdm"] = t; sys.modules["tqdm.auto"] = ta
fake = types.ModuleType("torch"); fake.from_numpy = lambda a: a; fake.Tensor = type("Tensor", (), {}); fake.__spec__ = None; sys.modules.setdefault("torch", fake)
from visual_vit import data, config
from visual_vit.config import RT

def brain(seed, size=300, shift=0):
    r = np.random.RandomState(seed); im = np.zeros((size, size + 40), np.uint8)
    cv2.ellipse(im, (size // 2 + 20 + shift, size // 2), (int(r.randint(80, 135)), int(r.randint(90, 145))), int(r.randint(0, 90)), 0, 360, 110, -1)
    for _ in range(25): cv2.circle(im, (int(r.randint(60, 280)), int(r.randint(60, 240))), int(r.randint(5, 40)), int(r.randint(40, 250)), -1)
    return cv2.GaussianBlur(im, (5, 5), 0)

def make(root, spec, off=0):
    n = off
    for sub, cls, count in spec:
        d = os.path.join(root, sub, cls); os.makedirs(d, exist_ok=True)
        for i in range(count):
            cv2.imwrite(os.path.join(d, f"{n}.jpg"), brain(n * 7 + i)); n += 1

tmp = tempfile.mkdtemp(); RT.out = os.path.join(tmp, "out"); os.makedirs(RT.out + "/cache")
src = os.path.join(tmp, "input", "brain-tumor-mri-dataset")
make(src, [("Training", c, 6) for c in ["glioma", "meningioma", "notumor", "pituitary"]] + [("Testing", c, 3) for c in ["glioma", "meningioma", "notumor", "pituitary"]])
# make 2 test images exact duplicates of train images -> must be removed
import shutil
tr0 = sorted(os.listdir(os.path.join(src, "Training", "glioma")))[0]
shutil.copy(os.path.join(src, "Training", "glioma", tr0), os.path.join(src, "Testing", "glioma", "dup.jpg"))
ext = os.path.join(tmp, "input", "brain-tumor-detection"); make(ext, [("yes", "", 4), ("no", "", 4)], off=5000)
ext2 = os.path.join(tmp, "input", "brain-mri-images-for-brain-tumor-detection"); make(ext2, [("yes", "", 3)], off=9000)

# norm_label / exact slug discovery
assert data.norm_label("glioma_tumor") == "glioma" and data.norm_label("no_tumor") == "notumor" and data.norm_label("yes") == "tumor"
assert data.norm_label("Training") is None
orig = data.find_root
data.find_root = lambda slug, base=os.path.join(tmp, "input"), maxdepth=4: orig(slug, base, maxdepth)
assert data.find_root("brain-tumor-detection").endswith("brain-tumor-detection")   # not the longer slug
df = data.scan(src); assert set(df.split) == {"train", "test"} and len(df) == 24 + 12 + 1, len(df)

# preprocessing for all 3 modes
for prep in ["raw", "crop", "crop_clahe"]:
    im, h = data.load_one(os.path.join(src, "Training", "glioma", tr0), 64, prep)
    assert im.shape == (64, 64) and im.dtype == np.uint8, prep
im, _ = data.load_one(os.path.join(src, "Training", "glioma", tr0), 64, "crop_clahe"); assert im.max() > 200   # rescaled to full range

# hamming + dedup through get_data
a = np.array([0, 1, 3], np.uint64); b = np.array([0, 2**63], np.uint64)
assert list(data.min_hamming(a, b)) == [0, 1, 2], data.min_hamming(a, b)
config.EXTERNALS[:] = [dict(name="br35h_bin", slug="brain-tumor-detection", kind="binary"),
                       dict(name="nav_bin", slug="brain-mri-images-for-brain-tumor-detection", kind="binary"),
                       dict(name="missing", slug="does-not-exist", kind="multi")]
D = data.get_data("crop_clahe", 64)
assert D["report"]["src_test_removed"] >= 1, D["report"]
assert D["tr"][0].shape == (24, 64, 64) and len(D["ext"]) == 2 and set(np.unique(D["ext"]["br35h_bin"][1])) == {0, 1}
print("data tests OK", D["report"])

# repo explorer on a synthetic mini repo
repo = os.path.join(tmp, "repo"); os.makedirs(repo + "/vit_pytorch")
open(repo + "/vit_pytorch/vit.py", "w").write('"""ViT."""\nimport torch\nfrom einops import rearrange\nclass Attention(Module):\n    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):\n        pass\nclass Transformer(Module):\n    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):\n        pass\ndef pair(t):\n    return t\n')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import inspect_repo; inspect_repo.main(repo, os.path.join(tmp, "map.md"))
m = open(os.path.join(tmp, "map.md")).read(); assert "Transformer(Module)" in m and "dim, depth, heads, dim_head, mlp_dim, dropout=0.0" in m
print("repo explorer OK")
