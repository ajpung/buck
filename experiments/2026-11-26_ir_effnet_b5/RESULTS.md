# Results: route infrared images to EfficientNet-B5

Analysis run once, 2026-11-29 21:33, `analyze.py` -> `outputs/results.json`.
No deviations from PROTOCOL.md. Locked test set not read (all three training
logs: "skipped (--test-policy none)").

## Verdict: routing IR -> B5 is NOT recommended (rule fails on 1, 2 and 3)

| Decision criterion | Result | Pass |
|---|---|---|
| 1. Confirmatory IR diff > 0 (n=26) | 0.615 -> 0.615, diff 0.000 (5 vs 5 discordant, p=1.0, CI -0.23..+0.23) | no |
| 2. Better on >= 2 of 3 seeds | 1 of 3 (s42 0.731->0.462, s43 0.462->0.577, s44 0.692->0.500) | no |
| 3. Overall within-one / QWK not worse | within-one 0.895->0.883, QWK 0.787->0.771 | no |
| 4. Leakage gate 5 | own-fold 0.627 vs other folds 1.000; per-seed OOF 0.636/0.632/0.628 | yes |

## Secondary

- All 52 IR: 0.481 -> 0.442 (10 vs 8 discordant, p=0.81).
- Hypothesis-generating 26 IR (expected to favour B5 via regression to the mean): 0.346 -> 0.269. B5 is worse even here.
- Overall 239, routed: acc 0.669 -> 0.661, MAE 0.452 -> 0.473. Pixel router: same accuracy, QWK 0.777.
- B5 on colour (descriptive): 0.722 -> 0.701.
- B5 alone overall (descriptive): acc 0.644, within-one 0.854, QWK 0.723, MAE 0.53 vs baseline 0.669 / 0.895 / 0.787 / 0.45.

## Interpretation

Under one controlled recipe and group-aware folds, EfficientNet-B5 at 600 px is
not better than `vit_base_dinov3` on IR, and is slightly worse overall. The
exploratory weekly-deer gap (website B5 13/27 vs ViT 9/27 on IR) is therefore
not explained by the architecture. Remaining explanations, none tested here:
the deployed checkpoint's different training recipe; its image-level random
splits (frames of the same animal in train and test) and possibly overlap
between its training images and the weekly deer; and chance (n=27).

Serving cost would have been two models; moot given the result.

## Recommendation

Keep a single colour+IR `vit_base_dinov3` ensemble as the swap candidate. If an
IR question remains, the proper test is the prospective weekly log (both
models' predictions recorded before NDA publishes the age).
