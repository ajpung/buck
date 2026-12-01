# Run log: deployment candidate

2026-11-30. Python is `buck-env/Scripts/python.exe`.

1. Inspected the website (read only): CPU serving (gunicorn, 1 worker), single
   torchvision B5 at 600 px, Grad-CAM on the last Conv2d, INTER_LINEAR resize.
2. Ensemble-size check from `../2026-11-26_ir_routing/outputs/baseline.npz`:
   averaging seeds does not help (table in PLAN.md). CPU latency of one ViT-B
   at 256 px: ~0.7 s (4 threads). Decision: ship one model.
3. User chose to train on all 297 pinned images (dev + the spent locked test).
4. PLAN.md written before training.
5. Check A (parity): deer_vit.py on CPU from raw files vs harness seed-42 OOF:
   239/239 argmax agree, max |dp| 0.0037, accuracy 0.682 both. PASS.
6. train_full.py launched (log `logs/train_full.log`).
7. Training done in 24.2 min (slower than the ~10 min guess because the
   diagnostic validation pass scores all 297 images every epoch). Fit 1.000
   on training images (diagnostic only).
8. check_final.py (`outputs/check_final.json`):
   - B fit 1.000 PASS.
   - C fp16 vs fp32: 297/297 argmax agree, max |dp| 9e-5; 164 MB vs 329 MB. PASS.
   - D CPU (4 threads): 0.73 s/photo end to end; website B5 600 px forward
     alone 1.21 s; ViT heatmap 2.4 s. PASS.
   - E heatmap: 0 failures on 297. PASS. Visual look: IR example sits on body
     and antlers; colour example is patchier, with some blobs on background
     (token Grad-CAM is noisier than CNN Grad-CAM). Acceptable, not pretty.
   - Post-pin weekly deer (descriptive, n=2): 0 exact, 2 within one.
   Artifacts: benchmark_runs/deploy_candidate/vit_base_dinov3_full_s42_{fp16,fp32}.pth
9. Prospective weekly log built: `../prospective_weekly_log/log_weekly.py`
   (rows keyed by file SHA-256; only photos predicted while still `xpx` are
   ever scored). First row: 261119 KY (IR), old B5 4.5, new ViT 2.5.
10. Replica check of the old B5 vs ages recorded from the live website: same
    answer on 46/61 weekly deer. The inputs differ (the website gets the
    user's interactive crop, the replica gets the saved squared file), so
    the CSV `AgeMyDeer` column and a model run on saved files are not
    interchangeable. Prediction is sensitive to the crop.
11. EXPLORATORY (not pre-registered) fair comparison on the same files, deer
    collected >= 250920 (after the B5 was trained, cutoff guessed from its
    name 251809): old B5 replica vs ViT held-out predictions (OOF ensemble
    for dev images, stored locked-test predictions for test images; not the
    single deployed model). Colour n=25: exact 9 vs 16 (only-old 1,
    only-ViT 8, p=0.039), within-one 19 vs 24. IR n=28: exact 15 vs 15,
    within-one 24 vs 24. All n=53: exact 24 vs 31, within-one 43 vs 48.
    The earlier "website wins on IR 13 vs 9" came from different inputs.
12. Website swap prepared on branch `vit-model` in a git worktree at
    `D:\Dropbox\AI Projects\deer-age-api-vit` (deer-age-api itself untouched,
    still on main). Changes: deer_vit.py added; app.py ViTAnalyzer +
    TRAILCAM_MODEL env switch (vit default, b5 rollback) + MODEL_DIR;
    requirements timm>=1.0.20. Uncommitted. Local test with Flask test
    client: /analyze returns the same age/confidence as deer_vit directly,
    heatmap renders; TRAILCAM_MODEL=b5 loads the old model. VIT_URL is a
    placeholder until the fp16 file is uploaded to Dropbox.
13. DEPLOYED 2026-12-01. deer-age-api main: 2d03c65 (ViT), dcfe20a (Dockerfile
    `&&` fix; the Jan 31 Dockerfile never built), b1e714a (TORCH_THREADS=2 cap).
    Live latency before the cap: 24-41 s (no heatmap), ~100 s (heatmap);
    after: 0.6-0.7 s and 1.7 s. Live API vs local deer_vit on 8 deer: 8/8 same
    age, worst |dp| 9e-7. (Most of those 8 were training images: this checks
    the deployment, not accuracy.)
