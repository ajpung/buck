# Run log: soft-label experiment

2026-12-01. Python is `buck-env/Scripts/python.exe` from repo root.

1. Found `--soft-labels` was a silent no-op: CSV vote cells are "59%",
   `float()` failed, 0 of 297 images matched. Fixed in
   src/buck/benchmark/data.py (strip "%"). Now 75/297 (60/239 dev, 31 IR).
2. Crowd vs NDA on the 60 voted dev images: plurality == answer 50, mostly
   one class younger otherwise; mean share on answer 0.55. Baseline OOF exact
   on these 60: 29 (they are hard weekly deer).
3. PROTOCOL.md written before training.
4. `snapshot_votes.py`: outputs/votes_snapshot.npz, CSV sha256
   a380fb99de4c06bcb11c751a86f29d6e881d44c3f6bb0300113ebc84bdc4cb24.
5. `oof.py` (arm `soft`) and `run_training.sh` derived from the B5 experiment
   by changing only the arm/model/flag. `analyze.py` dry run with baseline as
   both arms: all diffs 0. Baseline calibration: NLL 0.911, ECE 0.105, mean
   confidence 0.727 vs accuracy 0.669 (overconfident).
6. Training launched (background).
7. Training done 17:46 (3 x 10 folds; the one "error" grep hit per log is the
   CSV-mismatch notice). Gate 5: own-fold 0.648 vs 0.956, pass. Per-seed OOF
   0.657 / 0.632 / 0.669, ensemble 0.665.
8. analyze.py run once: not adopted. See RESULTS.md.
