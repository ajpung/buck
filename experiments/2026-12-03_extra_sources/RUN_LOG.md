# Run log: non-NDA sources (2026-12-03)

All commands from the repo root under `buck-env` (sklearn 1.7.1). `deer-age-api` untouched.

1. Wrote `PROTOCOL.md` (pre-registration) before any training or prediction.
2. `audit.py`: pinned the non-NDA images to
   `benchmark_runs/extra_sources/pinned_images/squared` (SHA-256 checked), and
   screened them against every NDA image in the live folder (labelled and `xpx`).
   - 232 non-NDA images, 22 sources (the protocol's "271" was a counting error of
     mine, recorded as a deviation; no rule depends on it).
   - Pre-registered rule (cos > 0.85 or Hamming <= 2, no age requirement)
     excluded 18; 214 kept (197 animal groups; 155 colour, 59 IR;
     ages 1.5/2.5/3.5/4.5/5.5 = 32/40/55/32/55).
   - Visual check of `outputs/pairs_sheet.jpg`: only the top pair (cos 0.957,
     BSC 250429_151129 vs NDA 250709_151129, mirrored copy, both 5.5) is a
     genuine cross-post. The rest are different deer in similar poses. The rule
     was applied as registered anyway.
3. `reverse.py` (no training): 30 baseline fold checkpoints averaged on the 214
   kept images -> 35.5% exact, 81.8% within one, mean signed error +0.27 classes.
4. `train.py --arm only` then `--arm plus` launched in sequence;
   logs in `logs/only.log`, `logs/plus.log`.
5. `analyze.py` written before either arm finished; writes `outputs/results.json`.
6. `only` finished (15-17 min/seed). Seeds 42/43/44: 0.343/0.368/0.326; ensemble 0.377 vs base 0.669
   (diff -29.3 pts, CI -39.1..-19.0, McNemar 101 vs 31, p = 7.6e-10). Pre-registered "comparable"
   rule: NOT met. Within-one 0.808 vs 0.895; QWK 0.634 vs 0.787; ECE 0.267.
   Unplanned descriptive breakdown: colour 35.3% vs 72.2% (p = 8e-12); IR 46.2% vs 48.1%
   (13 vs 12 discordant, p = 1.0). By true NDA age, exact accuracy 0.57/0.10/0.58/0.06/0.57
   for 1.5/2.5/3.5/4.5/5.5. The model almost never matches NDA on 2.5 and 4.5.
   `plus` started immediately after.
7. Stopped the original `plus` after ~10 min (no fold finished) and applied
   PROTOCOL Amendment A (non-NDA animals also cross-validated). Relaunched `plus`.
8. `plus` finished (~26 min/fold, 30 folds). NDA ensemble 0.657 vs base 0.669 (p = 0.75, not adopted);
   non-NDA out-of-fold 0.528; all 453 images 0.596. Leak gate passed. `RESULTS.md` written.
9. Paper: added one Discussion paragraph ("Dependence on the label source") with macros from make_numbers.py. Note: the kept images come from 23 outlets (the protocol said 22; my miscount, as with 271/232).
