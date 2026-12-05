"""Reverse transfer (PROTOCOL.md, descriptive): the 30 baseline NDA fold checkpoints, averaged,
predict the retained non-NDA images. No training.

Usage (repo root): buck-env/Scripts/python.exe experiments/2026-12-03_extra_sources/reverse.py
Writes outputs/reverse.npz.
"""
import json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark import architectures as arch
from buck.benchmark.data import decode_images, load_records
from buck.benchmark.ensemble import _probabilities

MODEL, SEEDS, CLASSES = "vit_base_dinov3", (42, 43, 44), [1.5, 2.5, 3.5, 4.5, 5.5]
RUN = ROOT / "benchmark_runs/nda_dino_yolo/final"
man = json.loads((HERE / "outputs/extra_manifest.json").read_text())
keep = {d["file"] for d in man["images"] if not d["excluded"]}
PIN = ROOT / "benchmark_runs/extra_sources/pinned_images/squared"
extra = [r for r in load_records(PIN, sources=tuple({d["source"] for d in man["images"]})) if r.filename in keep]
ye = np.array([CLASSES.index(r.age) for r in extra])
size, (mean, std) = arch.input_size(MODEL), arch.normalisation(MODEL)
Xe = decode_images(extra, size)
device = torch.device("cuda")
P = np.zeros((len(SEEDS), 10, len(extra), len(CLASSES)), np.float32)
for s, seed in enumerate(SEEDS):
    for k in range(10):
        ck = torch.load(RUN / f"{MODEL}_s{seed}/checkpoints/{MODEL}/fold{k + 1}.pth", map_location="cpu")
        m = arch.build_model(MODEL, len(CLASSES), pretrained=False)
        m.load_state_dict(ck["model_state_dict"]); m.to(device)
        P[s, k] = _probabilities(m, Xe, ye, 32, device, False, mean, std)
        del m, ck; torch.cuda.empty_cache()
p = P.mean((0, 1))
np.savez_compressed(HERE / "outputs/reverse.npz", prob=p, labels=ye, files=np.array([r.filename for r in extra]),
                    sources=np.array([r.source for r in extra]), channels=np.array([r.channel for r in extra]))
print("reverse transfer acc", float((p.argmax(1) == ye).mean()), "within-one",
      float((np.abs(p.argmax(1) - ye) <= 1).mean()))
