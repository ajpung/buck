"""Checks B-E from PLAN.md on the trained deployment model, plus descriptive
predictions on post-pin weekly deer (never trained on)."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, torch, torchvision
import deer_vit

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark.data import drop_rare_classes, load_records

PINNED = ROOT / "benchmark_runs" / "ir_routing" / "pinned_images" / "squared"
LIVE = ROOT / "trail cam" / "images" / "squared"
RUN = ROOT / "benchmark_runs" / "deploy_candidate"
torch.set_num_threads(4)

recs = drop_rare_classes(load_records(PINNED, ("NDA",), ("color", "grayscale")), 8)
assert len(recs) == 297
ages = sorted({r.age for r in recs})
names = {r.filename for r in recs}
late = [r for r in drop_rare_classes(load_records(LIVE, ("NDA",), ("color", "grayscale")), 8)
        if r.filename not in names]

m32 = deer_vit.load(RUN / "vit_base_dinov3_full_s42_fp32.pth")
m16 = deer_vit.load(RUN / "vit_base_dinov3_full_s42_fp16.pth")  # stored fp16, run in fp32
res = {}

# B + C: training-set fit, fp16 vs fp32 agreement
p32, p16, y = [], [], []
for r in recs:
    img = cv2.imread(r.path, cv2.IMREAD_COLOR)
    p32.append(deer_vit.predict(m32, img)["all_probabilities"])
    p16.append(deer_vit.predict(m16, img)["all_probabilities"])
    y.append(ages.index(r.age))
p32, p16, y = np.array(p32), np.array(p16), np.array(y)
res["B_training_fit_acc"] = float((p32.argmax(1) == y).mean())
res["B_pass"] = res["B_training_fit_acc"] > 0.9
res["C_fp16_argmax_agree"] = int((p32.argmax(1) == p16.argmax(1)).sum())
res["C_fp16_max_abs_diff"] = float(np.abs(p32 - p16).max())
res["C_pass"] = res["C_fp16_argmax_agree"] >= 296
res["C_sizes_mb"] = {p.name: round(p.stat().st_size / 2**20, 1) for p in RUN.glob("*.pth")}


# D: CPU latency, end to end (preprocess + forward), vs the website's B5 at 600 px
def timeit(fn, n=10):
    fn()
    t = time.time()
    for _ in range(n):
        fn()
    return (time.time() - t) / n


img = cv2.imread(recs[0].path, cv2.IMREAD_COLOR)
res["D_vit_s_per_photo"] = timeit(lambda: deer_vit.predict(m32, img))
b5 = torchvision.models.efficientnet_b5(weights=None).eval()
x600 = torch.randn(1, 3, 600, 600)
with torch.no_grad():
    res["D_website_b5_600_forward_s"] = timeit(lambda: b5(x600))
res["D_heatmap_s"] = timeit(lambda: deer_vit.heatmap(m32, img), n=3)
res["D_pass"] = res["D_vit_s_per_photo"] < 2.0

# E: heatmap renders on every image; save a few overlays to look at
ex = HERE / "outputs" / "heatmaps"
ex.mkdir(parents=True, exist_ok=True)
fails = 0
pick = set(np.random.default_rng(0).choice(len(recs), 8, replace=False).tolist())
for i, r in enumerate(recs):
    try:
        cam, rgb = deer_vit.heatmap(m32, cv2.imread(r.path, cv2.IMREAD_COLOR))
        assert cam.shape == (256, 256) and np.isfinite(cam).all()
        if i in pick:
            col = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
            over = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.55, col, 0.45, 0)
            cv2.imwrite(str(ex / f"{r.channel}_{r.filename}"), np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), over]))
    except Exception as e:  # noqa: BLE001
        fails += 1
        print("heatmap failed", r.filename, e)
res["E_heatmap_failures"] = fails
res["E_pass"] = fails == 0

# Descriptive: post-pin weekly deer (never trained on)
rows = []
for r in late:
    p = deer_vit.predict(m32, cv2.imread(r.path, cv2.IMREAD_COLOR))
    rows.append({"file": r.filename, "channel": r.channel, "true": r.age, "pred": p["age"],
                 "confidence": round(p["confidence"], 3)})
res["late_weekly_descriptive"] = {"n": len(rows), "exact": sum(r["true"] == r["pred"] for r in rows),
                                  "within_one": sum(abs(r["true"] - r["pred"]) <= 1 for r in rows),
                                  "rows": rows}

(HERE / "outputs" / "check_final.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "late_weekly_descriptive"}, indent=1))
print("late:", {k: v for k, v in res["late_weekly_descriptive"].items() if k != "rows"})
for r in rows:
    print(r)
