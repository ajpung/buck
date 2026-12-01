"""Check A (PLAN.md): deer_vit.py on CPU, from raw files, reproduces the harness's
seed-42 out-of-fold probabilities with the seed-42 fold checkpoints."""
import json
from pathlib import Path
import cv2, numpy as np, torch
import deer_vit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
PINNED = ROOT / "benchmark_runs" / "ir_routing" / "pinned_images" / "squared"
CKPT = ROOT / "benchmark_runs/nda_dino_yolo/final/vit_base_dinov3_s42/checkpoints/vit_base_dinov3"
B = np.load(ROOT / "experiments/2026-11-26_ir_routing/outputs/baseline.npz")
ref = B["oof"][0]  # seed 42 (SEEDS order 42, 43, 44)
torch.set_num_threads(8)

mine = np.zeros_like(ref)
for k in range(10):
    model = deer_vit.load(CKPT / f"fold{k + 1}.pth")
    for i in np.flatnonzero(B["fold"] == k):
        img = cv2.imread(str(PINNED / B["channels"][i] / B["files"][i]), cv2.IMREAD_COLOR)
        mine[i] = deer_vit.predict(model, img)["all_probabilities"]
    print("fold", k + 1, flush=True)

same = int((mine.argmax(1) == ref.argmax(1)).sum())
res = {"argmax_agree": same, "n": len(ref), "max_abs_diff": float(np.abs(mine - ref).max()),
       "acc_mine": float((mine.argmax(1) == B["labels"]).mean()),
       "acc_harness": float((ref.argmax(1) == B["labels"]).mean())}
res["pass"] = same >= 238 and res["max_abs_diff"] < 0.02
(HERE / "outputs").mkdir(exist_ok=True)
(HERE / "outputs" / "check_A_parity.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
