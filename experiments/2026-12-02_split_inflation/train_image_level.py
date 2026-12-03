"""Image-level-split arm (PROTOCOL.md). Same recipe as the baseline; only the folds differ.

Usage (repo root): buck-env/Scripts/python.exe experiments/2026-12-02_split_inflation/train_image_level.py
Writes outputs/image_level.npz (oof probabilities (seed, image, class) aligned to baseline.npz).
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark import architectures as arch
from buck.benchmark import compare_architectures as ca
from buck.benchmark.data import decode_images
from buck.benchmark.ensemble import _probabilities

spec = importlib.util.spec_from_file_location("oofmod", ROOT / "experiments/2026-11-26_ir_routing/oof.py")
o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)
records, class_ages, labels, groups, dev_idx, _ = o.split()   # asserts 297/239/58 and sklearn 1.7.1
B = np.load(ROOT / "experiments/2026-11-26_ir_routing/outputs/baseline.npz")
dev = [records[i] for i in dev_idx]
assert (np.array([r.filename for r in dev]) == B["files"]).all()

MODEL, SEEDS = "vit_base_dinov3", (42, 43, 44)
args = ca.parse_args(["--image-root", str(o.PINNED), "--models", MODEL, "--folds", "10", "--epochs", "60",
                      "--augmentation", "medium", "--train-multiplier", "8", "--split-seed", "1337",
                      "--select-metric", "qwk", "--min-class-count", "8", "--checkpoint-policy", "final",
                      "--test-policy", "none", "--no-profile"])
config = dict(ca.TRAIN_DEFAULTS)
config.update(max_epochs=args.epochs, patience=args.patience, augmentation=args.augmentation,
              batch_size=ca._batch_size(MODEL, args), train_multiplier=args.train_multiplier,
              pretrained=True, loss=args.loss, scheduler=args.scheduler, lr_gamma=args.lr_gamma,
              ordinal_sigma=args.ordinal_sigma, mixup=args.mixup,
              backbone_lr=arch.REGISTRY[MODEL]["backbone_lr"])
size, (mean, std) = arch.input_size(MODEL, None), arch.normalisation(MODEL)
images = decode_images(dev, size)
y = labels[dev_idx]
folds = list(StratifiedKFold(10, shuffle=True, random_state=1337).split(np.zeros(len(y)), y))
g = groups[dev_idx]
shared = sum(len(set(g[tr]) & set(g[va])) for tr, va in folds)
print(f"config {config}\nimage-level folds: {shared} animal(s) straddle train/val across folds", flush=True)

device = torch.device("cuda")
oof = np.zeros((len(SEEDS), len(y), len(class_ages)), np.float32)
fold_of = np.empty(len(y), int)
for s, seed in enumerate(SEEDS):
    ca.set_seed(seed)
    for k, (tr, va) in enumerate(folds, start=1):
        t = time.time()
        state, _, _, _ = ca.train_fold(MODEL, images[tr], y[tr], images[va], y[va], class_ages, config,
                                       device, seed=seed + k, select_metric="qwk", tta=False, verbose=False,
                                       policy="final", ema_decay=args.ema_decay)
        m = arch.build_model(MODEL, len(class_ages), config["dropout"], pretrained=False)
        m.load_state_dict(state); m.to(device)
        oof[s, va] = _probabilities(m, images[va], y[va], 32, device, False, mean, std)
        fold_of[va] = k - 1
        del m, state; torch.cuda.empty_cache()
        print(f"seed {seed} fold {k}: acc {(oof[s, va].argmax(1) == y[va]).mean():.3f} "
              f"({(time.time() - t) / 60:.1f} min)", flush=True)
    print(f"seed {seed} OOF acc {(oof[s].argmax(1) == y).mean():.3f}", flush=True)

(HERE / "outputs").mkdir(exist_ok=True)
np.savez_compressed(HERE / "outputs" / "image_level.npz", oof=oof, labels=y, fold=fold_of,
                    files=B["files"], groups=g, straddling_animals=shared)
print("ensemble OOF acc", float((oof.mean(0).argmax(1) == y).mean()))
