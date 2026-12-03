"""Visual-word tokenizers for RGB satellite patches: replace the pixel-patch linear projection by discrete codebook indices.

Two families (both expose .K, .centroids, .topk and __call__(x) -> (ids, weights) of shape (B,P,k)):
  * VWTokenizer  : dense-grid bag-of-visual-words. descriptor -> standardise -> PCA -> k-means codebook.
                   descriptors: pixel | hog | stats | hybrid ; hard (topk=1) or soft (topk>1) assignment.
  * VQTokenizer  : learned vocabulary, a small VQ-VAE with EMA codebook (one word per patch).
Inputs are (B,3,S,S) normalised images. Everything runs on the GPU, so training-time augmentation still works.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RT
from .augment import znorm, gpu_augment


# ----------------------------------------------------------------------------- patch helpers
def patchify(x, p, s):
    """(B,Ch,S,S) -> (B,P,Ch*p*p)  (stride s; s == p gives non-overlapping patches; channel-major layout)."""
    return F.unfold(x, p, stride=s).transpose(1, 2)


def gray(x):
    return x.mean(1, keepdim=True)


def n_patches(S, p, s):
    return ((S - p) // s + 1) ** 2


# ----------------------------------------------------------------------------- descriptors
def _hog_maps(x, nb=9):
    k = torch.tensor([[-1., 0., 1.]], device=x.device, dtype=x.dtype).view(1, 1, 1, 3)
    gx = F.conv2d(F.pad(x, (1, 1, 0, 0), mode="replicate"), k)
    gy = F.conv2d(F.pad(x, (0, 0, 1, 1), mode="replicate"), k.transpose(2, 3))
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    ori = torch.atan2(gy, gx) % math.pi
    pos = ori / math.pi * nb; lo = pos.floor(); fr = pos - lo
    lo = lo.long() % nb; hi = (lo + 1) % nb
    m = torch.zeros(x.size(0), nb, *x.shape[2:], device=x.device, dtype=x.dtype)
    m.scatter_add_(1, lo, mag * (1 - fr)); m.scatter_add_(1, hi, mag * fr)
    return m, mag


def desc_pixel(x, p, s):
    return patchify(x, p, s)


def desc_hog(x, p, s, nb=9):
    """9-bin soft-binned orientation histograms of the luminance on 2x2 sub-cells (36-d, L2-normalised) + log-energy (1-d)."""
    m, _ = _hog_maps(gray(x), nb)
    u = F.unfold(m, p, stride=s); B, _, P = u.shape
    d = u.view(B, nb, 2, p // 2, 2, p // 2, P).mean((3, 5)).permute(0, 4, 1, 2, 3).reshape(B, P, nb * 4)
    n = d.norm(dim=-1, keepdim=True)
    return torch.cat([d / (n + 1e-3), torch.log1p(n)], -1)


def desc_stats(x, p, s):
    """luminance mean/std + 8-bin luminance histogram + mean gradient magnitude (11-d)
       + per-channel patch mean and std (2*Ch-d): spectral/colour signature (water, vegetation, roofs)."""
    g = gray(x); pt = patchify(g, p, s); _, mag = _hog_maps(g)
    gm = patchify(mag, p, s).mean(-1, keepdim=True)
    e = [-0.6, -0.2, 0.2, 0.6, 1.0, 1.5, 2.0]
    bins = ([(pt < e[0]).float().mean(-1, keepdim=True)]
            + [((pt >= e[i - 1]) & (pt < e[i])).float().mean(-1, keepdim=True) for i in range(1, 7)]
            + [(pt >= e[-1]).float().mean(-1, keepdim=True)])
    ch = patchify(x, p, s); B, P, _ = ch.shape; ch = ch.reshape(B, P, x.size(1), p * p)
    return torch.cat([pt.mean(-1, keepdim=True), pt.std(-1, keepdim=True), gm] + bins + [ch.mean(-1), ch.std(-1)], -1)


DESCRIPTORS = {"pixel": [desc_pixel], "hog": [desc_hog], "stats": [desc_stats],
               "hybrid": [desc_pixel, desc_hog, desc_stats]}


@torch.no_grad()
def kmeans(X, K, iters=25, seed=0, chunk=32768):
    g = torch.Generator(device=X.device).manual_seed(seed)
    Cn = X[torch.randperm(len(X), generator=g, device=X.device)[:K]].clone()
    for _ in range(iters):
        a = torch.cat([torch.cdist(X[i:i + chunk], Cn).argmin(1) for i in range(0, len(X), chunk)])
        cnt = torch.bincount(a, minlength=K).float()
        S_ = torch.zeros_like(Cn).index_add_(0, a, X)
        rnd = X[torch.randint(len(X), (K,), device=X.device, generator=g)]
        Cn = torch.where((cnt == 0)[:, None], rnd, S_ / cnt.clamp(min=1)[:, None])
    return Cn


# ----------------------------------------------------------------------------- k-means visual words
class VWTokenizer:
    def __init__(self, method, patch, stride, K, pca_dim=64, topk=1, tau_scale=0.5):
        assert method in DESCRIPTORS, f"method must be one of {list(DESCRIPTORS)}"
        self.method, self.p, self.s, self.K = method, patch, stride, K
        self.pca_dim, self.topk, self.tau_scale = pca_dim, topk, tau_scale

    def raw_desc(self, x):
        return torch.cat([f(x, self.p, self.s) for f in DESCRIPTORS[self.method]], -1)

    def _proj(self, d):
        return ((d - self.mu) / self.sd * self.wv - self.pm) @ self.W

    @torch.no_grad()
    def fit(self, X, n_img=3000, iters=25, seed=0, **kw):
        dev = RT.device
        idx = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))[:n_img]
        ds = []
        for i in range(0, len(idx), 64):
            xb = znorm(X[idx[i:i + 64]].to(dev).float().div(255))
            if i == 0:
                self.dims = [f(xb[:2], self.p, self.s).shape[-1] for f in DESCRIPTORS[self.method]]
            d = self.raw_desc(xb).reshape(-1, sum(self.dims))
            ds.append(d[torch.rand(len(d), device=dev) < 0.5])
        Dm = torch.cat(ds)
        self.mu, self.sd = Dm.mean(0), Dm.std(0) + 1e-6
        if len(self.dims) > 1:   # hybrid: each descriptor block contributes equal total variance
            self.wv = torch.cat([torch.full((d,), 1 / math.sqrt(d), device=dev) for d in self.dims])
        else:
            self.wv = torch.ones(Dm.shape[1], device=dev)
        Z = (Dm - self.mu) / self.sd * self.wv
        self.pm = Z.mean(0); Zc = Z - self.pm
        if Z.shape[1] > self.pca_dim:
            _, evec = torch.linalg.eigh(Zc.T @ Zc / (len(Zc) - 1))
            self.W = evec[:, -self.pca_dim:].flip(1)
        else:
            self.W = torch.eye(Z.shape[1], device=dev)
        P = Zc @ self.W
        self.C = kmeans(P, self.K, iters, seed); self.centroids = self.C
        nn_d = torch.cat([torch.cdist(P[i:i + 32768], self.C).min(1).values for i in range(0, len(P), 32768)])
        self.tau = float(nn_d.mean()) * self.tau_scale
        return self

    @torch.no_grad()
    def __call__(self, x, chunk=65536):
        d = self.raw_desc(x); B, P, Dm = d.shape
        z = self._proj(d.reshape(-1, Dm)); I, W = [], []
        for i in range(0, len(z), chunk):
            dist = torch.cdist(z[i:i + chunk], self.C)
            if self.topk == 1:
                I.append(dist.argmin(1, keepdim=True)); W.append(torch.ones(len(dist), 1, device=z.device))
            else:
                dv, iv = dist.topk(self.topk, largest=False)
                I.append(iv); W.append(F.softmax(-dv / self.tau, 1))
        return torch.cat(I).view(B, P, -1), torch.cat(W).view(B, P, -1)


# ----------------------------------------------------------------------------- VQ-VAE visual words
class VQ(nn.Module):
    def __init__(self, K, d, decay=0.99, beta=0.25):
        super().__init__()
        self.K, self.d, self.decay, self.beta = K, d, decay, beta
        self.register_buffer("embed", torch.randn(K, d)); self.register_buffer("cs", torch.ones(K))
        self.register_buffer("ea", self.embed.clone()); self.register_buffer("inited", torch.tensor(0))

    def forward(self, z):
        B, d, h, w = z.shape
        zf = z.permute(0, 2, 3, 1).reshape(-1, d)
        if self.training and int(self.inited) == 0:
            self.embed.copy_(zf[torch.randint(len(zf), (self.K,), device=z.device)].detach())
            self.ea.copy_(self.embed); self.inited.fill_(1)
        dist = zf.pow(2).sum(1, keepdim=True) - 2 * zf @ self.embed.t() + self.embed.pow(2).sum(1)[None]
        idx = dist.argmin(1); zq = self.embed[idx]
        if self.training:
            with torch.no_grad():
                oh = F.one_hot(idx, self.K).float()
                self.cs.mul_(self.decay).add_(oh.sum(0), alpha=1 - self.decay)
                self.ea.mul_(self.decay).add_(oh.t() @ zf.detach(), alpha=1 - self.decay)
                n = self.cs.sum(); cs = (self.cs + 1e-5) / (n + self.K * 1e-5) * n
                self.embed.copy_(self.ea / cs[:, None])
                dead = self.cs < 0.05          # dead-code restart
                if dead.any():
                    r = zf[torch.randint(len(zf), (int(dead.sum()),), device=z.device)].detach()
                    self.embed[dead] = r; self.ea[dead] = r; self.cs[dead] = 1.0
        loss = self.beta * F.mse_loss(zf, zq.detach())
        zq = zf + (zq - zf).detach()
        return zq.view(B, h, w, d).permute(0, 3, 1, 2), idx.view(B, h * w), loss


class VQVAE(nn.Module):
    def __init__(self, K, patch, d=64, in_ch=3):
        super().__init__()
        n = int(math.log2(patch)); ch = [in_ch] + [min(32 * 2 ** i, 128) for i in range(n)]
        enc, dec = [], [nn.Conv2d(d, ch[-1], 3, 1, 1), nn.GELU()]
        for i in range(n): enc += [nn.Conv2d(ch[i], ch[i + 1], 4, 2, 1), nn.GELU()]
        for i in reversed(range(n)): dec += [nn.ConvTranspose2d(ch[i + 1], ch[i], 4, 2, 1)] + ([nn.GELU()] if i > 0 else [])
        self.enc = nn.Sequential(*enc, nn.Conv2d(ch[-1], d, 3, 1, 1)); self.dec = nn.Sequential(*dec); self.vq = VQ(K, d)

    def forward(self, x):
        zq, idx, l = self.vq(self.enc(x)); return self.dec(zq), l, idx


class VQTokenizer:
    def __init__(self, K, patch, stride, d=64, epochs=12):
        assert stride == patch, "VQ-VAE tokenizer needs non-overlapping patches (stride == patch)"
        self.K, self.p, self.d, self.epochs, self.topk, self.method = K, patch, d, epochs, 1, "vqvae"

    def fit(self, X, seed=0, aug="overhead", **kw):
        dev = RT.device
        torch.manual_seed(seed)
        net = VQVAE(self.K, self.p, self.d, X.shape[1]).to(dev); opt = torch.optim.Adam(net.parameters(), 2e-3)
        Xg = X.to(dev); N = len(Xg); bs = min(128, N)
        for _ in range(2 if RT.quick else self.epochs):
            net.train(); perm = torch.randperm(N, device=dev)
            for i in range(0, N - bs + 1, bs):
                x = znorm(gpu_augment(Xg[perm[i:i + bs]].float().div(255), aug))
                rec, vql, _ = net(x); loss = F.mse_loss(rec, x) + vql
                opt.zero_grad(); loss.backward(); opt.step()
        self.net = net.eval(); self.centroids = net.vq.embed.clone()
        return self

    @torch.no_grad()
    def __call__(self, x):
        idx = self.net.vq(self.net.enc(x))[1]
        return idx.unsqueeze(-1), torch.ones(*idx.shape, 1, device=x.device)


# ----------------------------------------------------------------------------- factory with cache
_TOK = {}


def get_tokenizer(vw, cfg, Xtr, seed):
    """vw = dict(method, K, [topk, pca, tau]). Codebook is fitted on the TRAINING split of the run only."""
    key = (vw["method"], cfg.patch, cfg.stride, vw["K"], vw.get("pca", 64), vw.get("tau", 0.5),
           seed, len(Xtr), cfg.prep, cfg.norm, cfg.train_frac, cfg.imb)
    if key not in _TOK:
        if vw["method"] == "vqvae":
            t = VQTokenizer(vw["K"], cfg.patch, cfg.stride)
        else:
            t = VWTokenizer(vw["method"], cfg.patch, cfg.stride, vw["K"], vw.get("pca", 64), 1, vw.get("tau", 0.5))
        _TOK[key] = t.fit(Xtr, seed=seed, aug=cfg.aug)
    t = _TOK[key]; t.topk = vw.get("topk", 1)
    return t
