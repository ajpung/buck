# Results: non-NDA sources (2026-12-03/04)

Protocol: `PROTOCOL.md` (incl. Amendment A). Numbers: `outputs/results.json` (from `analyze.py`).
Leak gate for `plus`: own-fold 0.661 vs other folds 1.000, pass.

## Primary (239 NDA dev images, 3-seed ensemble, paired with `base`)

| Arm | Accuracy | Diff vs base (95% cluster CI) | McNemar (base-only / arm-only right) | Within-one | QWK |
|---|---|---|---|---|---|
| `base` (NDA only) | 0.669 | - | - | 0.895 | 0.787 |
| `plus` (all images) | 0.657 | -1.3 (-6.6..+3.8) | 21 / 18, p = 0.75 | 0.900 | 0.793 |
| `only` (non-NDA only) | 0.377 | -29.3 (-39.1..-19.0) | 101 / 31, p = 7.6e-10 | 0.808 | 0.634 |

- **`plus`: not adopted** (decision rule needs p < 0.05 improvement). Per seed: 0.665/0.644/0.678
  (base 0.682/0.653/0.678). Colour 0.706 vs 0.722; IR 0.481 vs 0.481 (7/7 discordant).
  ECE 0.108 vs 0.105. Adding 214 images from other outlets neither helps nor measurably hurts
  agreement with NDA labels.
- **`only`: not comparable** (CI lower bound -39 < -5). IR is the exception, 0.462 vs 0.481.

## Non-NDA images (214, descriptive, Amendment A)

| Model | Exact | Within-one | QWK |
|---|---|---|---|
| NDA-only fold models (reverse transfer) | 0.355 | 0.818 | 0.600 |
| `plus`, out-of-fold | 0.528 | 0.869 | 0.763 |

The NDA-only models score 0.355 on the non-NDA labels and predict older (mean +0.27
classes; +0.9 yr for labels 1.5/2.5). Training on a sample of each outlet's images
lifts this to 0.528. The other outlets also disagree with each other: `plus` reaches
only 0.528 on them, against 0.657 on NDA, and per-source accuracy ranges from 0.77
(BHM, n = 56) to 0.47 (TND, n = 38) and 0.41 (ADH, n = 17). Small sources are uninterpretable.

All 453 images, `plus` out-of-fold: 0.596 exact, 0.885 within-one, QWK 0.779.

## Interpretation

1. Age labels are source-specific conventions, not one interchangeable ground truth.
   Cross-source exact agreement is ~35-38% in both directions, against ~67% within NDA.
   Within-one agreement stays high (81-82%), so the conventions differ by about one class.
2. More images from other outlets do not improve agreement with the NDA reference. Each
   extra image teaches a slightly different convention.
3. The deployed model (NDA-only ViT) stays.
4. For the paper: report as a "label source" analysis. It supports describing the
   target as "Age This poll consensus" rather than "true age", and it shows that a
   model's accuracy is only defined relative to the source that labelled it.

## Deviations

- The protocol said 271 non-NDA images; there are 232 (my counting error). 18 were
  excluded by the pre-registered duplicate rule, and only 1 of those is a real
  cross-post (by inspection).
- Amendment A (non-NDA held out per fold in `plus`) was made after `only` finished and
  before any `plus` result. The interrupted run had no finished fold and was discarded.
- The per-channel and per-true-age breakdowns of `only` were not pre-specified.
