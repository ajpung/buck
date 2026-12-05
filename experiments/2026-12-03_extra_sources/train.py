"""Arms `only` and `plus` (PROTOCOL.md). Same recipe as the baseline; only the training data differ.

Usage (repo root): buck-env/Scripts/python.exe experiments/2026-12-03_extra_sources/train.py --arm only|plus
Writes outputs/<arm>.npz: oof (seed, image, class) on the 239 NDA dev images, aligned to baseline.npz,
and for `plus` the full (seed, fold, image, class) tensor for the leakage matrix.
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark import architectures as arch
from buck.benchmark import compare_architectures as ca
from buck.benchmark.data import decode_images, load_records
from buck.benchmark.ensemble import _probabilities

ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=("only", "plus"), required=True)
ARM = ap.parse_args().arm

spec = importlib.util.spec_from_file_location("oofmod", ROOT / "experiments/2026-11-26_ir_routing/oof.py")
o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)
records, class_ages, labels, groups, dev_idx, folds = o.split()   # asserts 297/239/58, sklearn 1.7.1
B = np.load(ROOT / "experiments/2026-11-26_ir_routing/outputs/baseline.npz")
dev = [records[i] for i in dev_idx]
assert (np.array([r.filename for r in dev]) == B["files"]).all()
y = labels[dev_idx]
assert (y == B["labels"]).all()
fold_of = np.empty(len(y), int)
for k, (_, va) in enumerate(folds):
    fold_of[va] = k
assert (fold_of == B["fold"]).all(), "folds differ from the baseline"

man = json.loads((HERE / "outputs/extra_manifest.json").read_text())
keep = {d["file"] for d in man["images"] if not d["excluded"]}
PIN = ROOT / "benchmark_runs/extra_sources/pinned_images/squared"
extra = [r for r in load_records(PIN, sources=tuple({d["source"] for d in man["images"]})) if r.filename in keep]
assert len(extra) == man["n_kept"] == len(keep)
assert not keep & {r.filename for r in records}
ye = np.array([class_ages.index(r.age) for r in extra])
# Amendment A (PROTOCOL.md): `plus` also holds out a tenth of the non-NDA animals per fold,
# so every image (NDA dev and non-NDA) gets an out-of-fold prediction.
from sklearn.model_selection import StratifiedGroupKFold
ge = np.array([next(d["group"] for d in man["images"] if d["file"] == r.filename) for r in extra])
efolds = list(StratifiedGroupKFold(10, shuffle=True, random_state=1337).split(np.zeros(len(ye)), ye, ge))
for tr, va in efolds:
    assert not set(ge[tr]) & set(ge[va])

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
X, Xe = decode_images(dev, size), decode_images(extra, size)
print(f"arm {ARM}: {len(extra)} non-NDA images, {len(dev)} NDA dev images\nconfig {config}", flush=True)

device = torch.device("cuda")
C = len(class_ages)
oof = np.zeros((len(SEEDS), len(y), C), np.float32)
full = np.zeros((len(SEEDS), len(folds), len(y), C), np.float32) if ARM == "plus" else None


oof_e = np.zeros((len(SEEDS), len(ye), C), np.float32)


def fit_predict(Xtr, ytr, Xva, yva, seed, Xe_va=None):
    state, _, _, _ = ca.train_fold(MODEL, Xtr, ytr, Xva, yva, class_ages, config, device, seed=seed,
                                   select_metric="qwk", tta=False, verbose=False, policy="final",
                                   ema_decay=args.ema_decay)
    m = arch.build_model(MODEL, C, config["dropout"], pretrained=False)
    m.load_state_dict(state); m.to(device)
    p = _probabilities(m, X, y, 32, device, False, mean, std)   # every NDA dev image
    pe = (_probabilities(m, Xe_va, np.zeros(len(Xe_va), int), 32, device, False, mean, std)
          if Xe_va is not None else None)
    del m, state; torch.cuda.empty_cache()
    return p, pe


for s, seed in enumerate(SEEDS):
    ca.set_seed(seed)
    if ARM == "only":
        t = time.time()
        # validation arrays are only used for logging under policy 'final'; pass the NDA dev set
        oof[s], _ = fit_predict(Xe, ye, X, y, seed + 1)
        print(f"seed {seed}: acc {(oof[s].argmax(1) == y).mean():.3f} ({(time.time() - t) / 60:.1f} min)", flush=True)
    else:
        for k, ((tr, va), (etr, eva)) in enumerate(zip(folds, efolds), start=1):
            t = time.time()
            Xtr = np.concatenate([X[tr], Xe[etr]]); ytr = np.concatenate([y[tr], ye[etr]])
            full[s, k - 1], oof_e[s, eva] = fit_predict(Xtr, ytr, X[va], y[va], seed + k, Xe[eva])
            oof[s, va] = full[s, k - 1, va]
            print(f"seed {seed} fold {k}: NDA acc {(oof[s, va].argmax(1) == y[va]).mean():.3f}, "
                  f"non-NDA acc {(oof_e[s, eva].argmax(1) == ye[eva]).mean():.3f} "
                  f"({(time.time() - t) / 60:.1f} min)", flush=True)
        print(f"seed {seed} OOF acc NDA {(oof[s].argmax(1) == y).mean():.3f}, "
              f"non-NDA {(oof_e[s].argmax(1) == ye).mean():.3f}", flush=True)

np.savez_compressed(HERE / "outputs" / f"{ARM}.npz", oof=oof, labels=y, fold=fold_of, files=B["files"],
                    channels=B["channels"], groups=B["groups"], class_ages=np.array(class_ages),
                    extra_files=np.array([r.filename for r in extra]),
                    **({"full": full, "oof_extra": oof_e, "extra_labels": ye, "extra_groups": ge,
                        "extra_sources": np.array([r.source for r in extra]),
                        "extra_channels": np.array([r.channel for r in extra])} if full is not None else {}))
print("ensemble acc", float((oof.mean(0).argmax(1) == y).mean()), flush=True)
