"""Endpoints from PROTOCOL.md. Written before either training arm finished.

Usage (repo root): buck-env/Scripts/python.exe experiments/2026-12-03_extra_sources/analyze.py
Missing arms are skipped, so this can run after `only` alone.
"""
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUT = HERE / "outputs"
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark.metrics import ordinal_metrics

B = np.load(ROOT / "experiments/2026-11-26_ir_routing/outputs/baseline.npz")
ages = B["class_ages"].tolist()
y, groups, ir = B["labels"], B["groups"], B["channels"] == "grayscale"
ALL = np.ones(len(y), bool)


def metrics(pred, mask, truth=None):
    t = y if truth is None else truth
    return {k: float(v) for k, v in ordinal_metrics(t[mask], pred[mask], ages).items()}


def ece(p, truth):
    conf, ok = p.max(1), p.argmax(1) == truth
    bins = np.minimum((conf * 10).astype(int), 9)
    return float(sum(abs(ok[bins == k].mean() - conf[bins == k].mean()) * (bins == k).mean()
                     for k in range(10) if (bins == k).any()))


def paired(a, c, mask, n=10_000, seed=0):
    a_ok, c_ok = a == y, c == y
    oa, oc = int((a_ok & ~c_ok & mask).sum()), int((~a_ok & c_ok & mask).sum())
    p = binomtest(oc, oa + oc, 0.5).pvalue if oa + oc else 1.0
    d = c_ok.astype(float) - a_ok.astype(float)
    ug = np.unique(groups[mask])
    sums = np.array([d[mask & (groups == u)].sum() for u in ug])
    cnts = np.array([(mask & (groups == u)).sum() for u in ug])
    draws = np.random.default_rng(seed).integers(0, len(ug), (n, len(ug)))
    boot = sums[draws].sum(1) / cnts[draws].sum(1)
    return {"n": int(mask.sum()), "base_acc": float(a_ok[mask].mean()), "arm_acc": float(c_ok[mask].mean()),
            "diff": float(d[mask].mean()), "only_base_right": oa, "only_arm_right": oc,
            "exact_p": float(p), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


pb = B["oof"].mean(0); b = pb.argmax(1)
res = {"created": datetime.now().isoformat(timespec="seconds"),
       "base": {"metrics": metrics(b, ALL), "ece": ece(pb, y),
                "mean_signed_error_classes": float((b - y).mean())}}

for arm in ("only", "plus"):
    f = OUT / f"{arm}.npz"
    if not f.exists():
        continue
    A = np.load(f)
    for k in ("labels", "files", "fold"):
        assert (A[k] == B[k]).all(), (arm, k)
    pa = A["oof"].mean(0); a = pa.argmax(1)
    r = {"primary": paired(b, a, ALL),
         "metrics": {"all": metrics(a, ALL), "colour": metrics(a, ~ir), "ir": metrics(a, ir)},
         "base_metrics_by_channel": {"colour": metrics(b, ~ir), "ir": metrics(b, ir)},
         "paired_ir": paired(b, a, ir), "paired_colour": paired(b, a, ~ir),
         "per_seed_acc": {sd: float((A["oof"][i].argmax(1) == y).mean()) for i, sd in enumerate((42, 43, 44))},
         "ece": ece(pa, y), "mean_signed_error_classes": float((a - y).mean())}
    if arm == "plus":
        pred, fo = A["full"].argmax(-1), A["fold"]
        mat = np.array([[(pred[:, k, fo == j] == y[fo == j]).mean() for j in range(10)] for k in range(10)])
        diag, off = float(np.diag(mat).mean()), float(mat[~np.eye(10, dtype=bool)].mean())
        r["leak"] = {"own_fold": diag, "other_folds": off,
                     "gate_pass": bool(off - diag > 0.15 and abs(diag - np.mean(list(r["per_seed_acc"].values()))) < 0.10)}
        # Amendment A: out-of-fold predictions on the non-NDA images and on all images
        if "oof_extra" in A.files:
            pe, ye = A["oof_extra"].mean(0).argmax(1), A["extra_labels"]
            me = np.ones(len(ye), bool)
            src = A["extra_sources"]
            r["non_nda"] = {"metrics": metrics(pe, me, ye), "mean_signed_error_classes": float((pe - ye).mean()),
                            "colour": metrics(pe, A["extra_channels"] == "color", ye),
                            "ir": metrics(pe, A["extra_channels"] == "grayscale", ye),
                            "by_source": {s: {"n": int((src == s).sum()), "acc": float((pe[src == s] == ye[src == s]).mean())}
                                          for s in sorted(set(src.tolist()))}}
            ya, pa_all = np.concatenate([y, ye]), np.concatenate([a, pe])
            r["all_images"] = metrics(pa_all, np.ones(len(ya), bool), ya)
        r["decision_adopt"] = bool(r["primary"]["diff"] > 0 and r["primary"]["exact_p"] < 0.05
                                   and r["metrics"]["all"]["qwk"] >= res["base"]["metrics"]["qwk"]
                                   and r["leak"]["gate_pass"])
    else:
        r["decision_comparable"] = bool(r["primary"]["ci95"][0] > -0.05)
    res[arm] = r

f = OUT / "reverse.npz"
if f.exists():
    R = np.load(f)
    pr, t = R["prob"].argmax(1), R["labels"]
    m = np.ones(len(t), bool)
    rev = {"all": metrics(pr, m, t), "mean_signed_error_classes": float((pr - t).mean()),
           "colour": metrics(pr, R["channels"] == "color", t), "ir": metrics(pr, R["channels"] == "grayscale", t),
           "by_true_age": {str(ages[c]): {"n": int((t == c).sum()), "acc": float((pr[t == c] == c).mean()),
                                          "mean_pred_age": float(np.array(ages)[pr[t == c]].mean())}
                           for c in range(len(ages)) if (t == c).any()},
           "by_source": {}}
    for s in sorted(set(R["sources"].tolist())):
        k = R["sources"] == s
        rev["by_source"][s] = {"n": int(k.sum()), "acc": float((pr[k] == t[k]).mean()),
                               "within_one": float((abs(pr[k] - t[k]) <= 1).mean()),
                               "mean_signed_error": float((pr[k] - t[k]).mean())}
    res["reverse"] = rev
    # NDA-side reference for the same breakdown: base OOF by true age
    res["base"]["by_true_age"] = {str(ages[c]): {"n": int((y == c).sum()), "acc": float((b[y == c] == c).mean()),
                                                 "mean_pred_age": float(np.array(ages)[b[y == c]].mean())}
                                  for c in range(len(ages))}

(OUT / "results.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
