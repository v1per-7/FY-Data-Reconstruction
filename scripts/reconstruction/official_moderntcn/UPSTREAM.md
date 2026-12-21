# ModernTCN official imputation implementation

- Paper: ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis, ICLR 2024 Spotlight.
- Repository: https://github.com/luodhhh/ModernTCN
- Pinned commit: `56a9a2c018385cd5acef015378cae7f084d1b11c`.
- Source directory: `ModernTCN-imputation/`.
- MIT license retained in `LICENSE`; per-file upstream/local SHA-256 in `source_manifest.json`.

`model.py`, `layers.py`, and `revin.py` are copied from the official source.
Only two imports in `model.py` become package-relative. The unused upstream
general-purpose `Model` wrapper is bypassed by calling `ModernTCN` directly.
Upstream unused code is retained, rather than silently fixing unrelated branches.

The project adapter is outside this directory (`fy3c_moderntcn_training.py`).
It passes zero-filled missing values plus the visibility mask into the original
mask-aware instance normalization. Observed input values are preserved at output.
The original imputation MSE loss is evaluated only at artificially hidden,
originally observed entries. Natural missing values are never treated as truth.

Project configuration: one stage/block, width 32, kernels 31 and 5, patch size and
stride 1, dropout 0.1, one variable. This is a small daily-VSM configuration,
not the paper's ETTh2 hyperparameters or a claim to reproduce its scores.
The original model's unused forecast/time-feature/downsample modules are kept;
parameter reports distinguish total and gradient-active parameters.

Training split, fixed validation masks and MAE checkpoint selection reuse the
FY-3C SAITS comparison protocol; the original benchmark's random validation
masks and per-epoch test inspection are deliberately not reused. SAITS used
MAE-based ORT+MIT, so the comparison includes a difference in training objective.
