"""Heatmap figure on public-domain / CC BY photos the model never saw.

Usage (repo root): buck-env/Scripts/python.exe paper/scripts/make_heatmaps.py
Square crops are hand-placed around the animal (centre x, centre y, side as a
fraction of the shorter image side), mirroring how training images were cropped.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-30_deploy_candidate"))
import deer_vit

SRC = ROOT / "paper/figures/pd_source2"
credits = json.load(open(SRC / "CREDITS.json"))
files = sorted(SRC.glob("*.jpg"))
PICKS = {3: (0.47, 0.50, 1.00), 8: (0.47, 0.50, 0.95), 19: (0.55, 0.52, 0.95), 21: (0.45, 0.55, 0.95)}
model = deer_vit.load(ROOT / "benchmark_runs/deploy_candidate/vit_base_dinov3_full_s42_fp16.pth")

fig, axes = plt.subplots(2, len(PICKS), figsize=(7.0, 3.7))
used = []
for col, (i, (cx, cy, side)) in enumerate(PICKS.items()):
    im = cv2.imread(str(files[i])); h, w = im.shape[:2]
    s = int(side * min(h, w)); x0 = int(np.clip(cx * w - s / 2, 0, w - s)); y0 = int(np.clip(cy * h - s / 2, 0, h - s))
    crop = im[y0:y0 + s, x0:x0 + s]
    cam, rgb = deer_vit.heatmap(model, crop)
    p = deer_vit.predict(model, crop)
    axes[0, col].imshow(rgb); axes[1, col].imshow(rgb); axes[1, col].imshow(cam, cmap="jet", alpha=0.45)
    axes[0, col].set_title(f"({chr(97 + col)}) model: {p['age']} yr ({p['confidence']:.0%})", fontsize=8)
    for a in axes[:, col]:
        a.axis("off")
    c = credits[i]; used.append({"panel": chr(97 + col), "title": c["title"], "artist": c["artist"],
                                 "license": c["license"], "page": c["page"], "pred": p})
fig.tight_layout(pad=0.3)
fig.savefig(ROOT / "paper/figures/heatmaps.pdf", dpi=300)
(ROOT / "paper/figures/heatmaps_credits.json").write_text(json.dumps(used, indent=1))
for u in used:
    print(u["panel"], u["license"], "|", u["artist"], "|", u["pred"]["age"], round(u["pred"]["confidence"], 2))
