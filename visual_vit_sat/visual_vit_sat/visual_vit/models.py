"""Baseline ViT (vit_pytorch.ViT, 3-channel) vs Visual ViT (visual-word tokens), sharing the SAME transformer encoder.

Depends only on the vit_pytorch API confirmed from the repo:
  * vit_pytorch.ViT(image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool, channels, dim_head, dropout, emb_dropout)
  * vit_pytorch.vit.Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)   (Attention/FeedForward carry their own LayerNorm)
If the installed version's signatures differ, make_transformer() falls back to a local equivalent so the
comparison stays valid; check_vit_pytorch() tells you which path is used.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import C, CHANNELS, RT
from .tokenizers import get_tokenizer, n_patches, patchify

try:
    from vit_pytorch import ViT as _ViT
    from vit_pytorch.vit import Transformer as _Transformer
    HAVE_VIT_PYTORCH = True
except Exception:  # pragma: no cover
    _ViT = _Transformer = None
    HAVE_VIT_PYTORCH = False


class _Block(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        inner = heads * dim_head
        self.h, self.n1, self.n2 = heads, nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, inner * 3, bias=False); self.out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))
        self.ff = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp_dim, dim), nn.Dropout(dropout))
        self.p = dropout

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        x = x + self.out(a.transpose(1, 2).reshape(B, N, -1))
        return x + self.ff(self.n2(x))


class _FallbackTransformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([_Block(dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        for b in self.layers: x = b(x)
        return self.norm(x)


def make_transformer(cfg):
    kw = dict(dim=cfg.dim, depth=cfg.depth, heads=cfg.heads, dim_head=cfg.dim // cfg.heads, mlp_dim=cfg.mlp, dropout=cfg.drop)
    if _Transformer is not None:
        try:
            return _Transformer(**kw)
        except TypeError:
            print("[visual_vit] vit_pytorch.vit.Transformer signature differs -> using local fallback transformer")
    return _FallbackTransformer(**kw)


def check_vit_pytorch():
    """Print which vit_pytorch pieces are importable and their signatures."""
    import inspect
    print("vit_pytorch importable:", HAVE_VIT_PYTORCH)
    if HAVE_VIT_PYTORCH:
        print("ViT        :", inspect.signature(_ViT.__init__))
        print("Transformer:", inspect.signature(_Transformer.__init__))


class VisualViT(nn.Module):
    """Pixel-patch projection  ->  visual-word embedding lookup.

    token_i = LayerNorm( sum_j w_ij * E[id_ij] )            (hard word: k=1,w=1 ; soft: top-k softmax weights)
    fuse='add'     : token_i += pixel_patch_projection_i   (words + pixels)
    init='centroid': E initialised from a random projection of the codebook centroids
    word_drop      : replace a random fraction of tokens by a learned [MASK] embedding during training
    """
    def __init__(self, K, P, cfg, centroids=None, fuse="words", init="random", word_drop=0.0):
        super().__init__()
        dim = cfg.dim
        self.fuse, self.word_drop, self.p, self.st = fuse, word_drop, cfg.patch, cfg.stride
        self.emb = nn.Embedding(K, dim)
        if init == "centroid" and centroids is not None:
            R = torch.randn(centroids.shape[1], dim) / math.sqrt(centroids.shape[1])
            E = centroids.detach().cpu().float() @ R
            self.emb.weight.data.copy_((E - E.mean(0)) / (E.std() + 1e-6))
        self.ln_e = nn.LayerNorm(dim)
        if fuse == "add":
            pd = CHANNELS * cfg.patch ** 2
            self.pix = nn.Sequential(nn.LayerNorm(pd), nn.Linear(pd, dim), nn.LayerNorm(dim))
        self.mask_tok = nn.Parameter(torch.zeros(1, 1, dim))
        self.cls = nn.Parameter(torch.randn(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, P + 1, dim))
        self.drop = nn.Dropout(cfg.drop)
        self.tr = make_transformer(cfg)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, C)

    def tokens(self, idx, w, x=None):
        e = self.ln_e((self.emb(idx) * w.unsqueeze(-1)).sum(2))
        if self.training and self.word_drop > 0:
            m = torch.rand(e.shape[0], e.shape[1], 1, device=e.device) < self.word_drop
            e = torch.where(m, self.mask_tok.expand_as(e), e)
        if self.fuse == "add":
            e = e + self.pix(patchify(x, self.p, self.st))
        return e

    def forward(self, idx, w, x=None):
        e = self.tokens(idx, w, x)
        z = torch.cat([self.cls.expand(len(e), -1, -1), e], 1) + self.pos
        return self.head(self.norm(self.tr(self.drop(z))[:, 0]))


class VWNet(nn.Module):
    """image (B,3,S,S, normalised) -> logits. Tokenizer is frozen, lives outside state_dict, runs in fp32."""
    def __init__(self, tok, cfg):
        super().__init__()
        self._tok = [tok]
        self.core = VisualViT(tok.K, n_patches(cfg.img, cfg.patch, cfg.stride), cfg, tok.centroids,
                              cfg.fuse, cfg.init, cfg.word_drop)

    @property
    def tokenizer(self):
        return self._tok[0]

    def forward(self, x):
        with torch.no_grad(), torch.autocast(RT.dev_type, enabled=False):
            idx, w = self._tok[0](x.float())
        return self.core(idx, w, x if self.core.fuse == "add" else None)


def build_model(cfg, vw, Xtr, seed):
    """vw=None -> baseline vit_pytorch.ViT ; vw=dict(method,K,...) -> VWNet."""
    if vw is None:
        assert HAVE_VIT_PYTORCH, "pip install vit-pytorch (or add the cloned repo to sys.path)"
        return _ViT(image_size=cfg.img, patch_size=cfg.patch, num_classes=C, dim=cfg.dim, depth=cfg.depth, heads=cfg.heads,
                    mlp_dim=cfg.mlp, pool="cls", channels=CHANNELS, dim_head=cfg.dim // cfg.heads, dropout=cfg.drop, emb_dropout=cfg.drop)
    return VWNet(get_tokenizer(vw, cfg, Xtr, seed), cfg)
