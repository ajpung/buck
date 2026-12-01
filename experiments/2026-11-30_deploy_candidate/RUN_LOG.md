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
