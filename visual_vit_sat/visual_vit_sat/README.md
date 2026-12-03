# visual_vit_sat — Visual-Words ViT on satellite scenes (built on lucidrains/vit-pytorch)

**Contribution:** replace ViT's pixel-patch projection by a **visual-word tokenizer** (k-means codebook of RGB patch
descriptors with hard/soft assignment, or a learned VQ-VAE vocabulary) and compare with the baseline `vit_pytorch.ViT`
(same Transformer encoder, optimiser, data) on **EuroSAT** with **cross-sensor external validation**.

| role | dataset | notes |
|---|---|---|
| source | EuroSAT RGB (Sentinel-2, 27k, 64x64 px, 10 m/px, 10 classes) | any Kaggle copy; fixed stratified 80/20 split (seed 0) |
| external | UC Merced (21 cls, 256 px, 0.3 m) | 6 shared classes |
| external | NWPU-RESISC45 (45 cls, 256 px, 0.2-30 m) | 9 shared classes (no PermanentCrop) |
| external | AID (30 cls, 600 px, 0.5-8 m) | optional; folder names may differ -> check `describe_inputs()` |

Datasets are found by **folder-name content** (config.SOURCE / EXTERNALS signatures), not by slug. External class
mappings (`config.UCM_MAP`, `RESISC_MAP`, `AID_MAP`) are semantic approximations — state them in the paper. External
metrics are **closed-set over the shared classes** (probabilities restricted + renormalised) plus open-set accuracy.

## Layout
```
visual_vit/   config.py data.py augment.py tokenizers.py models.py imbalance.py engine.py experiments.py analysis.py
tools/inspect_repo.py     maps every file/class/signature of a cloned vit-pytorch repo
tests/test_data_and_tools.py   (no torch)    tests/test_smoke_torch.py   (synthetic, needs torch)
run_kaggle.ipynb          driver notebook
```
Put the contents of this folder at the **root of your GitHub repo** (so `visual_vit/` sits next to `run_kaggle.ipynb`).

## Design decisions
* Dataset-level per-channel normalisation by default (per-image z-score would erase absolute colour: water vs forest);
  per-image normalisation is an ablation (`norm="image"`).
* Overhead-imagery augmentation: rot90 + h/v flips (exact) + small scale/shift + photometric; `aug="upright"` ablation.
* Dedup is class-aware (same-class dHash within Hamming 2) on the source test split; externals are not deduped (different sensor).
* EuroSAT patches come from larger scenes: spatially adjacent patches can leak between train/test even after dedup — report it.
* Codebook is fitted on the training split of each run only; selection by validation macro-F1 only.
