"""Train the deployment model: the evaluated recipe, seed 42, on all 297 pinned images.

The config is built exactly as compare_architectures.run_holdout builds it, from
the same command line the baseline used (benchmark_runs/nda_dino_yolo), and
training goes through the harness's own train_fold. Under checkpoint policy
`final` the validation set selects nothing; it is given the training images
here only because train_fold requires one (its score is a fit diagnostic).

Usage (repo root): buck-env/Scripts/python.exe experiments/2026-11-30_deploy_candidate/train_full.py
"""
import hashlib, json, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark import architectures as arch
from buck.benchmark import compare_architectures as ca
from buck.benchmark.data import decode_images, drop_rare_classes, load_records

PINNED = ROOT / "benchmark_runs" / "ir_routing" / "pinned_images" / "squared"
OUT = ROOT / "benchmark_runs" / "deploy_candidate"
MODEL, SEED = "vit_base_dinov3", 42

args = ca.parse_args([
    "--image-root", str(PINNED), "--sources", "NDA", "--models", MODEL, "--folds", "10",
    "--epochs", "60", "--augmentation", "medium", "--train-multiplier", "8",
    "--seed", str(SEED), "--split-seed", "1337", "--select-metric", "qwk",
    "--min-class-count", "8", "--checkpoint-policy", "final", "--test-policy", "none",
    "--no-profile",
])
ca.set_seed(args.seed)
records = drop_rare_classes(load_records(PINNED, ("NDA",), ("color", "grayscale")), 8)
assert len(records) == 297, len(records)
class_ages = sorted({r.age for r in records})
labels = np.array([class_ages.index(r.age) for r in records])
size = arch.input_size(MODEL, None)
images = decode_images(records, size)

# Same construction as run_holdout (compare_architectures.py ~line 484).
config = dict(ca.TRAIN_DEFAULTS)
config.update(max_epochs=args.epochs, patience=args.patience, augmentation=args.augmentation,
              batch_size=ca._batch_size(MODEL, args), train_multiplier=args.train_multiplier,
              pretrained=not args.no_pretrained, loss=args.loss, scheduler=args.scheduler,
              lr_gamma=args.lr_gamma, ordinal_sigma=args.ordinal_sigma, mixup=args.mixup,
              backbone_lr=arch.REGISTRY[MODEL]["backbone_lr"])
print("config:", config, "size:", size, "n:", len(records), flush=True)

device = torch.device("cuda")
t0 = time.time()
state, fit, epochs, diag = ca.train_fold(
    MODEL, images, labels, images, labels, class_ages, config, device,
    seed=SEED, select_metric=args.select_metric, tta=False, verbose=True,
    policy="final", ema_decay=args.ema_decay,
)
minutes = (time.time() - t0) / 60
print(f"done in {minutes:.1f} min; training-set fit:", fit, flush=True)

files = sorted(f"{r.channel}/{r.filename}" for r in records)
meta = {
    "model_name": MODEL, "timm_name": "vit_base_patch16_dinov3", "image_size": size,
    "class_ages": class_ages, "seed": SEED, "recipe": config, "ema_decay": args.ema_decay,
    "trained_on_n": len(records), "trained_on_sha256": hashlib.sha256("\n".join(files).encode()).hexdigest(),
    "created": datetime.now().isoformat(timespec="seconds"),
    "preprocess": "BGR->RGB, cv2.resize INTER_AREA to 256, /255, ImageNet mean/std (deer_vit.preprocess)",
    "expected_accuracy_note": "out-of-fold single-model ~0.67 exact / ~0.90 within one (PLAN.md)",
}
OUT.mkdir(parents=True, exist_ok=True)
torch.save({"model_state_dict": state, **meta}, OUT / "vit_base_dinov3_full_s42_fp32.pth")
half = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
torch.save({"model_state_dict": half, **meta}, OUT / "vit_base_dinov3_full_s42_fp16.pth")
(HERE / "outputs").mkdir(exist_ok=True)
(HERE / "outputs" / "train_full.json").write_text(json.dumps(
    {**meta, "minutes": minutes, "training_set_fit": {k: float(v) for k, v in fit.items()},
     "epochs": epochs, "files": files}, indent=1))
