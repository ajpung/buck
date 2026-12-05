# Experiment: do the non-NDA images help, and can they stand in for NDA?

**Pre-registered 2026-12-03, before any training or prediction.** Deviations go
in `RESULTS.md`. `deer-age-api` is not touched.

## Questions

1. **Augment (arm `plus`).** Does adding every usable non-NDA image to the
   training data improve accuracy against the NDA (Age This) labels?
2. **Replace (arm `only`).** Does a model trained on the non-NDA images
   *alone* reach accuracy comparable to one trained on NDA images? This matters
   for the paper: NDA objects to Age This being the reference standard.
3. **Reverse transfer (descriptive, no training).** How well do the existing
   NDA-trained fold models agree with the non-NDA labels?

Context: `HANDOFF.md` records that, with an older model and 184 non-NDA
images, adding them lowered exact accuracy 0.618 -> 0.569 while raising QWK
0.702 -> 0.740, read then as a labelling-convention difference between sources.
The expectation going in is therefore *no gain in exact accuracy*.

## Data

- **NDA:** exactly `../2026-11-26_ir_routing/oof.py: split()` (pinned 297,
  239 dev / 58 locked test, buck-env sklearn 1.7.1). Locked test not decoded.
- **Non-NDA:** every `squared/{color,grayscale}/*.png` whose source field is
  not `NDA` (271 files, 22 sources), ages capped at 5.5 as for NDA (6.5-9.5 ->
  5.5). No class below 1.5 exists. Copied with SHA-256 to
  `benchmark_runs/extra_sources/pinned_images/` (`audit.py`); manifest in
  `outputs/extra_manifest.json`.
- **Cross-source duplicate exclusion (leakage control).** The same photograph
  can be published by NDA and by another outlet, possibly with a different
  age. A non-NDA image is **excluded from all arms** if, against *any* NDA image
  in the live folder (pinned 297 plus later weeks), its perceptual-hash
  distance is <= 2 **or** its ResNet-50 cosine similarity is > **0.85**, with
  **no** age-agreement requirement. This is deliberately looser than the 0.90
  same-age rule used within NDA, because a leak here costs more than a lost
  training image. Pairs are listed in `outputs/cross_source_pairs.csv` with both
  ages; the age agreement on genuine cross-posts is reported as a direct
  measure of inter-source label agreement.

## Arms (recipe = baseline: `vit_base_dinov3`, 60 epochs, medium aug, x8,
EMA final checkpoint, seeds 42/43/44, fold seed = seed + fold)

- **`base` (reused):** `../2026-11-26_ir_routing/outputs/baseline.npz`.
- **`plus`:** for each of the 10 baseline folds, train on (NDA dev train fold)
  + (all retained non-NDA images); predict the NDA validation fold. Same folds
  as `base`, so the comparison is paired image-by-image.
- **`only`:** train on all retained non-NDA images (one model per seed, no
  NDA image); predict all 239 NDA dev images. Note: trained on ~265 images vs
  ~215 per `base` fold; reported, not adjusted.
- **reverse (descriptive):** the 30 `base` fold checkpoints, averaged, predict
  the retained non-NDA images.

## Endpoints

- **Primary:** 3-seed-ensemble accuracy on the 239 NDA dev images,
  `plus` - `base` and `only` - `base`; exact McNemar; 95% cluster bootstrap CI
  over animal groups (10,000, seed 0).
- **Secondary:** within-one, QWK, MAE; per channel (colour / IR); per-seed
  accuracy; ECE; for `plus`, the leakage matrix gate as in previous arms.

## Decision rules (stated in advance)

- **`plus` is recommended for deployment** only if accuracy improves with
  McNemar p < 0.05 **and** QWK does not drop. Otherwise the deployed model is
  unchanged.
- **`only` is called "comparable to NDA"** if the lower 95% bound of
  `only` - `base` accuracy is above -5 points. Otherwise it is reported as
  not comparable, with the size of the gap.

## Order of execution

`audit.py` (pin + duplicate audit) -> `train.py --arm only` -> `train.py --arm plus`
-> `reverse.py` -> `analyze.py`. Runtime estimate: `only` ~1 h, `plus` ~15 h.

## Amendment A (2026-12-03, after `only` finished, before any `plus` result)

The user's question was "trained on ALL images, how does it perform", which the
original `plus` design (all non-NDA in every fold, scored on NDA only) answers
only for NDA images. `plus` is therefore changed so that each of the 10 folds
also holds out the non-NDA animals of one `StratifiedGroupKFold(10, shuffle,
random_state=1337)` fold (groups from `extra_manifest.json`). Fold k trains on
NDA-dev-train(k) + non-NDA-train(k). NDA folds are unchanged, so the paired
comparison with `base` stands. Each fold now sees ~193 rather than 214 non-NDA
images. Added endpoints, descriptive: `plus` OOF accuracy on the 214 non-NDA
images and on all 453 images, with the reverse-transfer result as the
NDA-only reference for the non-NDA images. Primary endpoint and decision rules
are unchanged. The interrupted run (~10 min, no fold had finished) was discarded.
