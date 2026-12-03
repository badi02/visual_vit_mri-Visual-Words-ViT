"""Staged experiment grid (hypotheses H1-H8) for EuroSAT -> UC Merced / RESISC45 / AID.
Protocol: explore with 1 seed -> choose by VALIDATION macro-F1 -> confirm with 5 seeds."""


def S(name, vw=None, **ov):
    """Experiment spec: name, vw (None = baseline ViT), CFG overrides."""
    return dict(name=name, vw=vw, ov=ov)


def pick_best(runner, suffix="_K256"):
    """Best visual-word descriptor by mean VALIDATION macro-F1 among the S1 runs (never uses test/external data)."""
    r = runner.res
    d = r[r.exp.str.startswith("VW_") & r.exp.str.endswith(suffix)]
    return d.groupby("method").val_f1.mean().idxmax()


def stages(best="hybrid", K=256):
    b = lambda **k: {"method": best, "K": K, **k}
    return {
        # H1/H2/H3: baseline vs every visual-word type; shared-class external eval + robustness benchmark on
        "S1_methods": [S("ViT_base", robust=True)] +
                      [S(f"VW_{m}_K{K}", vw=dict(method=m, K=K), robust=True) for m in ["pixel", "hog", "stats", "hybrid", "vqvae"]],
        # H5: vocabulary size
        "S2_K": [S(f"VW_{best}_K{k}", vw=b(K=k)) for k in [64, 128, 512, 1024]],
        # H5: patch size / overlap (baseline matched at the same patch). 64 px image: p4 -> 256 tokens, p16 -> 16 tokens
        "S3_patch": [S("ViT_base_p4", patch=4, stride=4, bs=64), S(f"VWp4_{best}", vw=b(), patch=4, stride=4, bs=64),
                     S("ViT_base_p16", patch=16, stride=16), S(f"VWp16_{best}", vw=b(), patch=16, stride=16),
                     S(f"VWp8s4_{best}", vw=b(), patch=8, stride=4, bs=64)],
        # H5: soft assignment
        "S4_soft": [S(f"VWsoft{k}_{best}", vw=b(topk=k)) for k in [3, 5]] + [S(f"VWsoft3t1_{best}", vw=b(topk=3, tau=1.0))],
        # H6: fusion / init / word masking
        "S5_fusion": [S(f"VWadd_{best}", vw=b(), fuse="add"), S(f"VWcinit_{best}", vw=b(), init="centroid"),
                      S(f"VWdrop10_{best}", vw=b(), word_drop=0.10), S(f"VWadd_cinit_{best}", vw=b(), fuse="add", init="centroid")],
        # H7: imbalance strategies, natural distribution (EuroSAT is only mildly imbalanced: 2000-3000 per class)
        "S6_imb_natural": [S(f"ViT_base_{st}", strategy=st) for st in ["wce", "cb", "sampler", "focal", "la"]] +
                          [S(f"VW_{best}_{st}", vw=b(), strategy=st) for st in ["wce", "cb", "sampler", "focal", "la"]],
        # H4/H7: synthetic long-tail (imbalance factor 10 and 50)
        "S7_longtail": [S(f"ViT_base_IF{f}_{st}", imb=f, strategy=st) for f in [10, 50] for st in ["ce", "wce", "la", "sampler"]] +
                       [S(f"VW_{best}_IF{f}_{st}", vw=b(), imb=f, strategy=st) for f in [10, 50] for st in ["ce", "wce", "la", "sampler"]],
        # H4: data efficiency (1% of the training pool is ~200 images)
        "S8_lowdata": [S(f"ViT_base_frac{fr}", train_frac=fr) for fr in [0.02, 0.05, 0.1, 0.25]] +
                      [S(f"VW_{best}_frac{fr}", vw=b(), train_frac=fr) for fr in [0.02, 0.05, 0.1, 0.25]],
        # H8: preprocessing / normalisation / augmentation ablations (defaults: raw, dataset, overhead = S1)
        "S9_prep": [S(f"ViT_base_{pp}", prep=pp) for pp in ["stretch", "clahe"]] + [S(f"VW_{best}_{pp}", vw=b(), prep=pp) for pp in ["stretch", "clahe"]] +
                   [S("ViT_base_norm-image", norm="image"), S(f"VW_{best}_norm-image", vw=b(), norm="image"),
                    S("ViT_base_aug-upright", aug="upright"), S(f"VW_{best}_aug-upright", vw=b(), aug="upright")],
    }
