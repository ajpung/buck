"""Prospective weekly log: old website model (EfficientNet-B5) vs new ViT on new NDA deer.

Run it any time (e.g. each week after saving the new crop):

    buck-env/Scripts/python.exe experiments/prospective_weekly_log/log_weekly.py

What it does, in order:
  1. For every `*_xpx_NDA.png` in trail cam/images/squared/{color,grayscale}
     (age not yet published) that is not in the log, predicts with BOTH models
     and appends a row with a timestamp. Rows are keyed by the file's SHA-256,
     which survives the rename from xpx to the real age.
  2. For every logged row still ungraded, looks for a file with the same
     SHA-256 whose name now carries an age, and fills in the true age.
  3. Prints the running score.

Rules that keep this honest:
  - Only photos predicted while still `xpx` are ever scored. A photo whose age
    was already known when first seen is never added (no grading after the fact).
  - Rows are only appended or have `true_age` filled; predictions are never
    rewritten. Model files are hashed into each row.
  - Neither model trained on any xpx photo (the ViT trained on the 297 pinned
    images, the B5 on 2025 data), so every scored row is out-of-sample.

Old model inference mirrors deer-age-api/app.py SingleModelAnalyzer exactly
(cv2 default INTER_LINEAR resize to 600, ImageNet normalisation). The checkpoint
is read from deer-age-api but nothing there is written.
"""
import csv, hashlib, sys
from datetime import datetime
from pathlib import Path
import cv2, numpy as np, torch, torch.nn as nn, torchvision
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "experiments" / "2026-11-30_deploy_candidate"))
import deer_vit  # noqa: E402

SQUARED = ROOT / "trail cam" / "images" / "squared"
OLD_CKPT = Path(r"D:\Dropbox\AI Projects\deer-age-api\251809_enb5.pth")
NEW_CKPT = ROOT / "benchmark_runs" / "deploy_candidate" / "vit_base_dinov3_full_s42_fp16.pth"
LOG = HERE / "weekly_log.csv"
AGES = (1.5, 2.5, 3.5, 4.5, 5.5)
FIELDS = ["sha256", "file_at_logging", "channel", "logged_at",
          "old_b5_age", "old_b5_conf", "new_vit_age", "new_vit_conf",
          "old_model_sha256", "new_model_sha256", "true_age", "graded_at", "file_graded"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def sha(path, n=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read() if n is None else f.read(n))
    return h.hexdigest()


def load_old():
    ck = torch.load(OLD_CKPT, map_location="cpu", weights_only=False)
    assert ck["model_name"] == "efficientnet_b5"
    m = torchvision.models.efficientnet_b5(weights=None)
    f = m.classifier[-1].in_features
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(f, 512), nn.ReLU(inplace=True),
                                 nn.Dropout(0.15), nn.Linear(512, 256), nn.ReLU(inplace=True),
                                 nn.Dropout(0.075), nn.Linear(256, 5))
    m.load_state_dict(ck["model_state_dict"], strict=True)
    return m.eval(), tuple(ck["image_size"])


@torch.no_grad()
def predict_old(model, size, bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size[1], size[0]))  # app.py: default interpolation
    x = (torch.FloatTensor(rgb.astype(np.float32) / 255.0).permute(2, 0, 1) - MEAN) / STD
    p = torch.softmax(model(x.unsqueeze(0)), 1)[0].numpy()
    return AGES[int(p.argmax())], float(p.max())


def age_of(name):
    field = name.split("_")[-2]
    return None if field == "xpx" else float(field.replace("p", "."))


def main():
    rows = list(csv.DictReader(open(LOG, newline=""))) if LOG.exists() else []
    known = {r["sha256"] for r in rows}
    files = sorted(p for c in ("color", "grayscale") for p in (SQUARED / c).glob("*_NDA.png"))
    pending = [p for p in files if p.name.split("_")[-2] == "xpx"]
    now = datetime.now().isoformat(timespec="seconds")

    new = [p for p in pending if sha(p) not in known]
    if new:
        torch.set_num_threads(4)
        old, size = load_old()
        vit = deer_vit.load(NEW_CKPT)
        old_h, new_h = sha(OLD_CKPT, 1 << 24), sha(NEW_CKPT, 1 << 24)  # first 16 MB: id only
        for p in new:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            oa, oc = predict_old(old, size, bgr)
            v = deer_vit.predict(vit, bgr)
            rows.append({"sha256": sha(p), "file_at_logging": p.name, "channel": p.parent.name,
                         "logged_at": now, "old_b5_age": oa, "old_b5_conf": round(oc, 3),
                         "new_vit_age": v["age"], "new_vit_conf": round(v["confidence"], 3),
                         "old_model_sha256": old_h, "new_model_sha256": new_h,
                         "true_age": "", "graded_at": "", "file_graded": ""})
            print(f"logged {p.name}: old {oa} ({oc:.2f})  new {v['age']} ({v['confidence']:.2f})")

    ungraded = [r for r in rows if not r["true_age"]]
    if ungraded:
        hashes = {sha(p): p for p in files if age_of(p.name) is not None}
        for r in ungraded:
            p = hashes.get(r["sha256"])
            if p is not None:
                r.update(true_age=age_of(p.name), graded_at=now, file_graded=p.name)
                print(f"graded {p.name}: true {r['true_age']}")

    with open(LOG, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)

    g = [r for r in rows if r["true_age"]]
    print(f"\n{len(rows)} logged, {len(g)} graded, {len(rows) - len(g)} awaiting NDA age")
    if not g:
        return
    t = np.array([float(r["true_age"]) for r in g])
    o = np.array([float(r["old_b5_age"]) for r in g])
    n = np.array([float(r["new_vit_age"]) for r in g])
    ir = np.array([r["channel"] == "grayscale" for r in g])
    for label, m in (("all", np.ones_like(ir)), ("colour", ~ir), ("infrared", ir)):
        if m.sum():
            print(f"{label:9s} n={m.sum():3d}  exact old {int((o == t)[m].sum()):3d} new {int((n == t)[m].sum()):3d}"
                  f"   within-one old {int((abs(o - t) <= 1)[m].sum()):3d} new {int((abs(n - t) <= 1)[m].sum()):3d}")
    only_o, only_n = int(((o == t) & (n != t)).sum()), int(((n == t) & (o != t)).sum())
    p = binomtest(only_n, only_o + only_n).pvalue if only_o + only_n else 1.0
    print(f"exact: only old right {only_o}, only new right {only_n}, McNemar exact p = {p:.3f}")


if __name__ == "__main__":
    main()
