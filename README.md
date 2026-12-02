# visual_vit_mri — Visual-Words ViT for brain MRI (built on lucidrains/vit-pytorch)

**Contribution:** replace ViT's pixel-patch linear projection by a **visual-word tokenizer** (discrete codebook of
patch descriptors, hard or soft assignment, or a learned VQ-VAE vocabulary) and compare it with the baseline
`vit_pytorch.ViT` — same Transformer encoder, same optimiser, same data, on brain-MRI classification with
external validation, imbalance handling and robustness benchmarks.

## Layout
```
visual_vit/
  config.py        CFG dataclass, constants, dataset slugs (SOURCE / EXTERNALS), runtime (GPU, output dir)
  data.py          discovery, MRI preprocessing (crop/CLAHE/rescale), dHash near-duplicate removal, caching
  augment.py       GPU augmentation, per-image z-score, 9-corruption robustness benchmark
  tokenizers.py    descriptors (pixel/hog/stats/hybrid) + GPU k-means codebook (hard/soft) + VQ-VAE tokenizer
  models.py        VisualViT / VWNet (re-use vit_pytorch.vit.Transformer) + baseline builder + compat check
  imbalance.py     ce / wce / cb / focal / logit-adjust / sampler, synthetic long-tail subsampling
  engine.py        training loop, metrics (4-class + tumour-vs-no-tumour), resumable Runner (results.csv)
  experiments.py   staged grid for hypotheses H1-H8, validation-only model selection
  analysis.py      summaries, McNemar + paired bootstrap, bar plots, codebook visualisation
tools/inspect_repo.py   maps every file/class/signature of a cloned vit-pytorch repo
tests/                  test_data_and_tools.py (no torch) · test_smoke_torch.py (synthetic, needs torch)
run_kaggle.ipynb        thin driver notebook
```

## Kaggle setup
1. Add datasets: `masoudnickparvar/brain-tumor-mri-dataset` (source), `sartajbhuvaji/brain-tumor-classification-mri`,
   `ahmedhamada0/brain-tumor-detection`, `navoneel/brain-mri-images-for-brain-tumor-detection` (external). Verify slugs;
   edit `config.EXTERNALS` or pass `path=` if they differ.
2. Upload this folder as a Kaggle Dataset (e.g. `visual-vit-mri`) **or** copy it to `/kaggle/working`.
3. Internet ON for `git clone` of vit-pytorch (or attach it as a dataset).
4. Open `run_kaggle.ipynb`.

## Design decisions worth stating in the paper
* Baseline and Visual ViT share the identical encoder (`vit_pytorch.vit.Transformer`); only the tokenizer differs.
* Codebook is fitted on the **training split of each run only**; model selection uses **validation macro-F1 only**.
* Near-duplicates between train and test/external sets are removed (64-bit dHash, Hamming <= 4). The datasets have no
  patient IDs, so slice-level leakage can remain — report it as a limitation.
* The tokenizer is frozen (outside `state_dict`) and runs in fp32 inside `torch.no_grad()`.
