# Results: soft labels (NDA poll vote shares)

Analysis run once, 2026-12-01 17:47, `analyze.py` -> `outputs/results.json`.
No deviations from PROTOCOL.md. Votes confirmed active in every training log
("[votes] 75 of 297"). Locked test not read.

## Verdict: NOT adopted (rule fails on 1, 2 and QWK)

| Criterion | Result | Pass |
|---|---|---|
| 1. Ensemble accuracy diff > 0 | 0.669 -> 0.665 (12 vs 11 discordant, p=1.0, CI -0.045..+0.036) | no |
| 2. Better on >= 2 of 3 seeds | 0 of 3 (0.682->0.657, 0.653->0.632, 0.682->0.669) | no |
| 3. Within-one / QWK not worse | within-one 0.895->0.900 (ok); QWK 0.787->0.757 | no |
| 4. Gate 5 | own-fold 0.648 vs other folds 0.956 | yes |

## Secondary

- Voted 60: 0.483 -> 0.450. IR 52: 0.481 -> 0.519 (6 vs 8, p=0.79). MAE 0.452 -> 0.469.
- **Calibration improved:** NLL 0.911 -> 0.846, ECE 0.105 -> 0.080; mean
  confidence 0.727 -> 0.668 against accuracy 0.669 -> 0.665. The baseline is
  overconfident by ~6 points; the soft arm's confidence matches its accuracy.

## Interpretation

Vote shares do not make the model more accurate here; per-seed accuracy fell
on all three seeds, consistent with the crowd's lean toward younger ages
adding noise. They do make the stated confidence honest. That benefit can
likely be had without changing training, by temperature-scaling the deployed
model's outputs (fit on out-of-fold predictions). That would be a separate,
pre-registered step.
