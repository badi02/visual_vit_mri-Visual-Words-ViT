"""Staged experiment grid (hypotheses H1-H8). Protocol: explore with 1 seed -> choose by VALIDATION F1 -> confirm with 5 seeds."""


def S(name, vw=None, **ov):
    """Experiment spec: name, vw (None = baseline ViT), CFG overrides."""
    return dict(name=name, vw=vw, ov=ov)


def pick_best(runner, suffix="_K512"):
    """Best visual-word descriptor by mean VALIDATION macro-F1 among S1 runs (never uses test data)."""
    r = runner.res
    d = r[r.exp.str.startswith("VW_") & r.exp.str.endswith(suffix)]
    return d.groupby("method").val_f1.mean().idxmax()


def stages(best="hog"):
    b = lambda **k: {"method": best, "K": 512, **k}
    return {
        # H1/H2/H3: baseline vs every visual-word type; robustness benchmark on
        "S1_methods": [S("ViT_base", robust=True)] +
                      [S(f"VW_{m}_K512", vw=dict(method=m, K=512), robust=True) for m in ["pixel", "hog", "stats", "hybrid", "vqvae"]],
        # H5: vocabulary size
        "S2_K": [S(f"VW_{best}_K{K}", vw=b(K=K)) for K in [128, 256, 1024, 2048]],
        # H5: patch size / overlap (baseline matched at the same patch)
        "S3_patch": [S("ViT_base_p32", patch=32, stride=32), S(f"VWp32_{best}", vw=b(), patch=32, stride=32),
                     S(f"VWp16s8_{best}", vw=b(), patch=16, stride=8, bs=32)],
        # H5: soft assignment
        "S4_soft": [S(f"VWsoft{k}_{best}", vw=b(topk=k)) for k in [3, 5]] + [S(f"VWsoft3t1_{best}", vw=b(topk=3, tau=1.0))],
        # H6: fusion / init / word masking
        "S5_fusion": [S(f"VWadd_{best}", vw=b(), fuse="add"), S(f"VWcinit_{best}", vw=b(), init="centroid"),
                      S(f"VWdrop10_{best}", vw=b(), word_drop=0.10), S(f"VWadd_cinit_{best}", vw=b(), fuse="add", init="centroid")],
        # H7: imbalance strategies, natural distribution
        "S6_imb_natural": [S(f"ViT_base_{st}", strategy=st) for st in ["ce", "cb", "sampler", "focal", "la"]] +
                          [S(f"VW_{best}_{st}", vw=b(), strategy=st) for st in ["ce", "cb", "sampler", "focal", "la"]],
        # H4/H7: synthetic long-tail
        "S7_longtail": [S(f"ViT_base_IF{f}_{st}", imb=f, strategy=st) for f in [10, 50] for st in ["ce", "wce", "la", "sampler"]] +
                       [S(f"VW_{best}_IF{f}_{st}", vw=b(), imb=f, strategy=st) for f in [10, 50] for st in ["ce", "wce", "la", "sampler"]],
        # H4: data efficiency
        "S8_lowdata": [S(f"ViT_base_frac{fr}", train_frac=fr) for fr in [0.1, 0.25, 0.5]] +
                      [S(f"VW_{best}_frac{fr}", vw=b(), train_frac=fr) for fr in [0.1, 0.25, 0.5]],
        # H8: preprocessing ablation (crop_clahe = S1)
        "S9_prep": [S(f"ViT_base_{pp}", prep=pp) for pp in ["raw", "crop"]] +
                   [S(f"VW_{best}_{pp}", vw=b(), prep=pp) for pp in ["raw", "crop"]],
    }
