# Experiment: how much does image-level cross-validation inflate the estimate?

**Pre-registered 2026-12-02, before training.** For the TMLR paper. Deviations
go in `RESULTS.md`.

## Question

On the same 239 development images, with the same model and recipe, how much
higher is the cross-validated accuracy when folds are split by **image**
(frames of one animal may sit in train and validation, as in the 2025
preprint) than when split by **animal** (StratifiedGroupKFold, the baseline)?

This is a measurement of an evaluation artefact, not a model comparison: the
image-level number is expected to be optimistic, and the question is by how
much on this corpus.

## Design

- Images, labels, animal groups and the 239-image dev pool: exactly
  `../2026-11-26_ir_routing/oof.py: split()` (pinned corpus, buck-env,
  sklearn 1.7.1). The locked test set is not decoded.
- **Image-level arm (new):** `StratifiedKFold(10, shuffle=True,
  random_state=1337)` on the dev labels, ignoring groups. Training through
  `compare_architectures.train_fold` with the config built exactly as in
  `../2026-11-30_deploy_candidate/train_full.py` (the evaluated recipe), fold
  seed = seed + fold as in the harness, seeds 42/43/44, policy `final`.
- **Animal-level arm (reused):** baseline OOF from
  `../2026-11-26_ir_routing/outputs/baseline.npz`.

## Endpoints

- **Primary:** 3-seed-ensemble OOF accuracy, image-level minus animal-level
  (descriptive, with a cluster bootstrap CI over animal groups, 10,000, seed 0;
  and exact McNemar).
- **Secondary:** the same for within-one, QWK and MAE; per-seed accuracy;
  accuracy restricted to the 62 images whose animal has more than one image
  (where leakage can occur) vs the 177 singletons (where it cannot; any
  difference there is noise and calibrates the comparison).

## Expectation stated in advance

Only 26 animals (62 images) have more than one image, so the inflation should
be concentrated in those 62 and modest overall. A difference among singletons
would indicate noise, not leakage.
