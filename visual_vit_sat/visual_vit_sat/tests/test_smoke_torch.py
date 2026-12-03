"""Torch smoke test on synthetic RGB data (no datasets needed). Run on Kaggle / any machine with torch + vit-pytorch:
    !python tests/test_smoke_torch.py
Exercises every tokenizer (hard/soft), VisualViT fusion/init/word-drop, overlapping patches, all imbalance strategies,
both augmentation modes, both normalisations, the Runner end-to-end (train -> val -> test -> shared-class external -> robustness),
5-fold CV path and the paired statistics."""
import os, sys, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from visual_vit import data, analysis
from visual_vit.config import CFG, init_runtime, RT, C
from visual_vit.models import build_model, check_vit_pytorch
from visual_vit.tokenizers import get_tokenizer, n_patches
from visual_vit.engine import Runner
from visual_vit.augment import gpu_augment, znorm, CORRUPTIONS
from visual_vit.imbalance import build_loss, subsample, STRATEGIES

init_runtime(out=tempfile.mkdtemp(), quick=True); check_vit_pytorch()
S = 32; g = torch.Generator().manual_seed(0)
def synth(n, classes=range(C)):
    cl = list(classes); y = torch.tensor([cl[i % len(cl)] for i in range(n)])
    X = (torch.rand(n, 3, S, S, generator=g) * 90).to(torch.uint8)
    for i in range(n):
        c = int(y[i]); X[i, c % 3, 4 + 2 * (c // 3): 14 + 2 * (c // 3), 6:22] += 120      # class-dependent coloured bar
    return X, y
Xtr, ytr = synth(300); Xte, yte = synth(100); Xa, ya_ = synth(60, [1, 0, 7]); Xb, yb_ = synth(60, range(9))
mean = Xtr.float().div(255).mean((0, 2, 3)).view(1, 3, 1, 1); std = Xtr.float().div(255).std((0, 2, 3)).view(1, 3, 1, 1)
data._DATA[("raw", S)] = dict(tr=(Xtr, ytr), te=(Xte, yte), ext={"ucmerced": (Xa, ya_), "resisc45": (Xb, yb_)}, stats=(mean, std), report={})

base = CFG(img=S, patch=8, stride=8, dim=64, depth=2, heads=4, mlp=128, bs=32, epochs=2, seeds=(0,), warmup=1)
RT.mean, RT.std, RT.norm = mean, std, "dataset"
x = torch.rand(4, 3, S, S, device=RT.device)
for aug in ["overhead", "upright"]:
    a = gpu_augment(x, aug); assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1
for nm in ["dataset", "image"]:
    RT.norm = nm; z = znorm(x); assert z.shape == x.shape and torch.isfinite(z).all()
RT.norm = "dataset"
for n, fn in CORRUPTIONS.items():
    assert fn(x).shape == x.shape, n
xn = znorm(x); P = n_patches(S, 8, 8)
for m in ["pixel", "hog", "stats", "hybrid", "vqvae"]:
    for k in ([1, 3] if m != "vqvae" else [1]):
        tok = get_tokenizer(dict(method=m, K=32, topk=k), base, Xtr, 0)
        ids, w = tok(xn)
        assert ids.shape == (4, P, k) and w.shape == ids.shape and int(ids.max()) < 32, (m, k, ids.shape)
        assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-4)
        net = build_model(base, dict(method=m, K=32, topk=k), Xtr, 0).to(RT.device)
        assert net(xn).shape == (4, C)
for fuse, init, wd in [("add", "centroid", 0.1), ("words", "random", 0.0)]:
    cfg = CFG(**{**base.__dict__, "fuse": fuse, "init": init, "word_drop": wd})
    net = build_model(cfg, dict(method="hybrid", K=32), Xtr, 0).to(RT.device).train(); assert net(xn).shape == (4, C)
cfg = CFG(**{**base.__dict__, "stride": 4}); net = build_model(cfg, dict(method="hog", K=32), Xtr, 0).to(RT.device); assert net(xn).shape == (4, C)
for s in STRATEGIES:
    lf, sw = build_loss(s, ytr, 0.1); assert float(lf(torch.randn(8, C, device=RT.device), ytr[:8].to(RT.device))) > 0
sel = subsample(ytr.numpy(), 1.0, 10, 0); cnt = np.bincount(ytr.numpy()[sel], minlength=C)
assert cnt.max() / cnt.min() >= 8 and len(subsample(ytr.numpy(), 0.5, 0, 0)) < len(ytr)

R = Runner(base)
R.run("ViT_base", robust=True); R.run("VW_hybrid", vw=dict(method="hybrid", K=32), robust=True)
R.run("VW_vq", vw=dict(method="vqvae", K=32)); R.run("VW_soft", vw=dict(method="hog", K=32, topk=3), strategy="la", aug="upright", norm="image")
R.run("cv_probe", fold=0, vw=dict(method="pixel", K=32), seeds=(0,))
assert "ext_ucmerced_f1" in R.res.columns and "ext_resisc45_open_acc" in R.res.columns
print(analysis.summarize(R).T.head(14)); print(analysis.compare(R, "VW_hybrid", "ViT_base", base=base, boot=50))
print("SMOKE TEST PASSED")
