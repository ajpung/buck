# Results: image-level vs animal-level cross-validation

Training finished 2026-12-02 ~21:40 (3 seeds x 10 folds, `logs/train.log`);
stats in `outputs/results.json`. Locked test not decoded.

**Deviation from PROTOCOL.md:** the protocol said the multi-image subset was
62 images; that is the whole-corpus count. In the 239-image dev pool it is 49
images from 21 animals (13 of the 62 are in the locked test set). The analysis
uses the dev-pool subset; nothing else changed.

| subset | n | animal-level | image-level | diff | discordant (animal-only / image-only) | exact p | cluster CI |
|---|---|---|---|---|---|---|---|
| all dev | 239 | 0.669 | 0.699 | +0.029 | 13 / 20 | 0.30 | -0.026..+0.088 |
| multi-image animals | 49 | 0.796 | 0.959 | +0.163 | 0 / 8 | 0.008 | 0.000..+0.346 |
| singleton animals | 190 | 0.637 | 0.632 | -0.005 | 13 / 12 | 1.00 | -0.058..+0.047 |

Per-seed image-level OOF: 0.690 / 0.695 / 0.682 (animal-level 0.682 / 0.653 / 0.682).
44 animals straddled train/validation across the 10 image-level folds.

Interpretation: inflation is real and confined to animals with several images,
exactly where leakage is possible (singletons: no change, as predicted). On
this corpus only ~20% of dev images belong to such animals, so the overall
inflation is ~3 points and not significant at n=239; a corpus with more
video frames per animal would inflate more, in proportion to its duplication.
