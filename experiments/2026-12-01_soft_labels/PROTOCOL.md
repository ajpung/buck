# Experiment: train on NDA poll vote shares (soft labels)

**Pre-registered 2026-12-01, before any soft-label model was trained.** Do not
edit after results exist; deviations go in `RESULTS.md`.

Reuses the pinned corpus, folds, baseline predictions and leakage machinery of
`../2026-11-26_ir_routing/` (read its PROTOCOL.md first).

## Question

Does training `vit_base_dinov3` on the NDA weekly poll's vote distribution
(where one exists) instead of a one-hot NDA answer improve out-of-fold
accuracy over the identical model trained on hard labels?

## Background found while setting this up

`load_vote_targets` (src/buck/benchmark/data.py) parsed the CSV's vote cells
with `float()`, but the CSV stores them as `"59%"`. Every row failed, so
`--soft-labels` silently trained on hard labels (0 of 297 images matched on
2026-12-01). Fixed the same day by stripping the `%`; nothing else in the
loader changed. Earlier soft-label results (README: "+0.010 qwk, vanished
under repetition") cannot be trusted to have used votes at all.

After the fix: 75 of 297 pinned images carry a vote distribution, 60 of the
239 dev images (31 of them IR). On those 60, the crowd's plurality equals the
NDA answer 50 times, is one class younger 8 times, two younger once, one older
once; mean vote share on the NDA answer 0.55.

## Design

| | baseline (reused) | soft arm (new) |
|---|---|---|
| model | `vit_base_dinov3`, 256 px | same |
| labels | one-hot NDA answer (label smoothing 0.1) | vote shares where available (train folds only), one-hot + smoothing elsewhere |
| runs | `benchmark_runs/nda_dino_yolo/final` | `benchmark_runs/soft_labels/soft/vit_base_dinov3_s{42,43,44}` |
| shared | pinned 297-image corpus, split seed 1337, 10 group-aware folds, seeds 42/43/44, 60 epochs, medium augmentation, multiplier 8, checkpoint policy final, select metric qwk, min class 8, `test_policy none`, `buck-env` | identical, plus `--soft-labels` |

Validation is always scored against the NDA answer (harness behaviour). The
votes come from `trail cam/image_metadata.csv`; its SHA-256 and the exact
per-image targets used are snapshotted to `outputs/votes_snapshot.npz` before
training. No tuning, no mixing weight, one arm.

## Leakage controls

As before: pinned corpus, `buck-env` (sklearn 1.7.1, asserted), harness
`assert_no_leakage` per fold, the vote mask restricted to dev images by the
harness, and gate 5 (each checkpoint x each fold; off-diagonal minus diagonal
accuracy > 0.15, diagonal within 0.10 of mean per-seed OOF). Votes are a
training signal only and never touch a validation image's score.

## Endpoints (all out-of-fold, 239 dev images, 3-seed ensemble)

- **Primary:** exact accuracy, soft minus baseline. Exact McNemar; cluster
  bootstrap over animal groups (10,000, seed 0).
- **Secondary:** within-one, QWK, MAE; per-seed accuracy; the 60 voted dev
  images; the 52 IR images; calibration of the predicted probabilities
  (negative log-likelihood and 10-bin expected calibration error), because the
  website shows the confidence.

## Power, stated in advance

Run-to-run noise of this pipeline is about +/-0.015 accuracy (README).
Differences under ~3 points will not be distinguishable from noise on 239
images. A null result is the expected outcome and will be reported as such.

## Decision rule

Adopt soft labels (and retrain the website model with them) only if **all**:

1. ensemble accuracy difference > 0;
2. accuracy better on at least 2 of 3 seeds;
3. within-one and QWK not worse;
4. gate 5 passes.

Provisional if p >= 0.05. A deployment retrain would be a separate, logged
step, with the same parity checks as `../2026-11-30_deploy_candidate`.
