"""Torch smoke test on synthetic data (no datasets needed). Run on Kaggle/any machine with torch + vit-pytorch:
    !python tests/test_smoke_torch.py
Exercises: every tokenizer (hard/soft), VisualViT fusion/init/word-drop, all imbalance strategies,
the Runner end-to-end (train -> val -> test -> external -> robustness) and the paired statistics."""
import os, sys, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from visual_vit import config, data, analysis
from visual_vit.config import CFG, init_runtime, RT, C
from visual_vit.models import build_model, check_vit_pytorch
from visual_vit.tokenizers import get_tokenizer, n_patches
from visual_vit.engine import Runner
from visual_vit.imbalance import build_loss, subsample, STRATEGIES

init_runtime(out=tempfile.mkdtemp(), quick=True); check_vit_pytorch()
S = 64; g = torch.Generator().manual_seed(0)
def synth(n):
    y = torch.arange(n) % C; X = (torch.rand(n, S, S, generator=g) * 120).to(torch.uint8)
    for i in range(n): X[i, 16 + 8 * int(y[i]) : 28 + 8 * int(y[i]), 16:40] += 100     # class-dependent bright bar
    return X, y
Xtr, ytr = synth(160); Xte, yte = synth(48); Xe, ye = synth(40)
data._DATA[("crop_clahe", S)] = dict(tr=(Xtr, ytr), te=(Xte, yte), ext={"ext_multi": (Xe, ye, "multi"), "ext_bin": (Xe, (ye != 2).long(), "binary")}, report={})

base = CFG(img=S, patch=16, stride=16, dim=64, depth=2, heads=4, mlp=128, bs=16, epochs=2, seeds=(0,))
x = torch.randn(4, 1, S, S, device=RT.device)
for m in ["pixel", "hog", "stats", "hybrid", "vqvae"]:
    for k in ([1, 3] if m != "vqvae" else [1]):
        tok = get_tokenizer(dict(method=m, K=32, topk=k), base, Xtr, 0)
        ids, w = tok(x); P = n_patches(S, 16, 16)
        assert ids.shape == (4, P, k) and w.shape == ids.shape and ids.max() < 32, (m, k, ids.shape)
        assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-4)
        net = build_model(base, dict(method=m, K=32, topk=k), Xtr, 0).to(RT.device)
        assert net(x).shape == (4, C)
for fuse, init, wd in [("add", "centroid", 0.1), ("words", "random", 0.0)]:
    cfg = CFG(**{**base.__dict__, "fuse": fuse, "init": init, "word_drop": wd})
    net = build_model(cfg, dict(method="hog", K=32), Xtr, 0).to(RT.device).train(); assert net(x).shape == (4, C)
# stride < patch (overlapping words)
cfg = CFG(**{**base.__dict__, "stride": 8}); net = build_model(cfg, dict(method="hog", K=32), Xtr, 0).to(RT.device); assert net(x).shape == (4, C)
for s in STRATEGIES:
    lf, sw = build_loss(s, ytr, 0.1); assert float(lf(torch.randn(8, C, device=RT.device), ytr[:8].to(RT.device))) > 0
assert len(subsample(ytr.numpy(), 1.0, 10, 0)) < len(ytr) and len(subsample(ytr.numpy(), 0.5, 0, 0)) < len(ytr)

R = Runner(base)
R.run("ViT_base", robust=True); R.run("VW_hog", vw=dict(method="hog", K=32), robust=True)
R.run("VW_vq", vw=dict(method="vqvae", K=32)); R.run("VW_soft", vw=dict(method="hog", K=32, topk=3), strategy="la")
R.run("cv_probe", fold=0, vw=dict(method="pixel", K=32), seeds=(0,))
print(analysis.summarize(R).T.head(12)); print(analysis.compare(R, "VW_hog", "ViT_base", base=base, boot=50))
print("SMOKE TEST PASSED")
