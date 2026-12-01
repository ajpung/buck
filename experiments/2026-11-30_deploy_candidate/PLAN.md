# Deployment candidate: one `vit_base_dinov3` for the website

Written 2026-11-30, **before** the deployment model was trained. Decisions here
are fixed in advance so nothing is chosen by looking at a score. Deviations go
in `RUN_LOG.md`.

Nothing in `D:\Dropbox\AI Projects\deer-age-api` is changed by this work. The
output is a checkpoint plus a self-contained predictor (`deer_vit.py`) that the
website can adopt later.

## What the evidence says (all from earlier experiments, out-of-fold)

| models averaged | accuracy | within one | QWK | MAE |
|---|---|---|---|---|
| 1 (seed 42 / 43 / 44) | 0.682 / 0.653 / 0.682 | 0.895 / 0.887 / 0.908 | 0.790 / 0.774 / 0.791 | 0.44 / 0.48 / 0.43 |
| 3 (all seeds) | 0.669 | 0.895 | 0.787 | 0.45 |

Averaging seeds does not help, and 30 models would take ~21 s per photo on
CPU (measured: ~0.7 s per ViT-B at 256 px, 4 threads). **Ship one model.**

## Decisions (fixed before training)

1. **Recipe:** identical to the evaluated one (`benchmark_runs/nda_dino_yolo`,
   `compare_architectures.train_fold`): `vit_base_dinov3`, 256 px, 60 epochs,
   cosine, AdamW (backbone lr 3e-5 from the registry, head 5e-4), weight decay
   0.05, label smoothing 0.1, dropout 0.3, medium augmentation, train
   multiplier 8, batch 24, class-balanced sampling, EMA 0.999, checkpoint
   policy `final` (validation selects nothing).
2. **Seed 42**, chosen now because it is the harness default. Not chosen by
   score (seeds 42 and 44 tie on OOF accuracy anyway).
3. **Training data: all 297 pinned images** (239 dev + 58 locked-test), at the
   user's choice on 2026-11-30. The locked test set was spent on 2026-11-08;
   from now on it is training data and can never again be an unbiased test.
   Future checks come from new weekly deer.
   Corpus: `benchmark_runs/ir_routing/pinned_images/squared`, the same as
   `../2026-11-26_ir_routing/corpus_manifest.json`.
4. **Expected accuracy to quote:** the out-of-fold single-model figures above
   (~0.67 exact, ~0.90 within one), which came from models trained on ~215
   images. A model trained on 297 should be no worse; we do not claim a
   higher number without new evidence.

## Checks (pass/fail written in advance)

- **A. Preprocessing parity.** `deer_vit.py`, reading the raw PNG files on the
  CPU, must reproduce the harness's seed-42 out-of-fold probabilities (from
  `../2026-11-26_ir_routing/outputs/baseline.npz`) using the seed-42 fold
  checkpoints: same argmax on >= 238 of 239 images (allowing one
  float/fp16 tie) and max |dp| < 0.02. This proves the standalone code matches
  what was evaluated.
- **B. Training sanity.** The final model must fit its training data
  (accuracy > 0.9 on the 297). This is not an accuracy estimate.
- **C. fp16 export.** Halving the file size must not change predictions:
  identical argmax on >= 296 of 297 images vs fp32.
- **D. CPU latency** < 2 s per photo at 4 threads (website budget; the current
  B5 at 600 px is the reference, also measured).
- **E. Heatmap.** The website's Grad-CAM picks the last `Conv2d`, which in a
  ViT is the patch embedding, so it would draw noise. `deer_vit.py` provides a
  token Grad-CAM on the last transformer block. Pass = renders without error on
  every image; examples saved for a visual look.
- **Descriptive only:** predictions on post-pin weekly deer (never trained on),
  for the prospective log. Too few to judge accuracy.
