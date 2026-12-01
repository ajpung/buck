"""Endpoints from PROTOCOL.md. Written and dry-run before any soft-label result existed.

Usage: buck-env/Scripts/python.exe analyze.py
       (SOFT_NPZ=<path> overrides the soft arm's file, for dry runs only)
"""
import json, os, sys
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark.metrics import ordinal_metrics

B = np.load(HERE.parent / "2026-11-26_ir_routing" / "outputs" / "baseline.npz")
soft_path = Path(os.environ.get("SOFT_NPZ", HERE / "outputs" / "soft.npz"))
S = np.load(soft_path)
for k in ("labels", "files", "channels", "groups", "fold"):
    assert (B[k] == S[k]).all(), f"arms disagree on {k}"
if "SOFT_NPZ" not in os.environ:
    assert json.loads((HERE / "outputs" / "soft_gates.json").read_text())["leak_gate_pass"]

V = np.load(HERE / "outputs" / "votes_snapshot.npz")
voted_files = set(V["files"][V["has_vote"]].tolist())
ages = B["class_ages"].tolist()
y, groups, files = B["labels"], B["groups"], B["files"]
ir = B["channels"] == "grayscale"
voted = np.isin(files, list(voted_files))
assert voted.sum() == 60, voted.sum()

pb, ps = B["oof"].mean(0), S["oof"].mean(0)
b, s = pb.argmax(1), ps.argmax(1)
allm = np.ones(len(y), bool)


def metrics(pred, mask):
    return {k: float(v) for k, v in ordinal_metrics(y[mask], pred[mask], ages).items()}


def calibration(p):
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())
    conf, ok = p.max(1), p.argmax(1) == y
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = float(sum(abs(ok[bins == k].mean() - conf[bins == k].mean()) * (bins == k).mean()
                    for k in range(10) if (bins == k).any()))
    return {"nll": nll, "ece": ece, "mean_confidence": float(conf.mean())}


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
    return {"n": int(mask.sum()), "baseline_acc": float(a_ok[mask].mean()), "soft_acc": float(c_ok[mask].mean()),
            "diff": float(d[mask].mean()), "only_baseline_right": oa, "only_soft_right": oc,
            "exact_p": float(p), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


res = {"created": datetime.now().isoformat(timespec="seconds"), "soft_file": str(soft_path),
       "csv_sha256": str(V["csv_sha256"])}
res["primary_overall_accuracy"] = paired(b, s, allm)
res["per_seed"] = {str(sd): {"baseline": float((B["oof"][i].argmax(1) == y).mean()),
                             "soft": float((S["oof"][i].argmax(1) == y).mean())}
                   for i, sd in enumerate((42, 43, 44))}
res["seeds_improved"] = int(sum(v["soft"] > v["baseline"] for v in res["per_seed"].values()))
res["secondary"] = {
    "overall_metrics": {"baseline": metrics(b, allm), "soft": metrics(s, allm)},
    "voted_60": paired(b, s, voted),
    "ir_52": paired(b, s, ir),
    "calibration": {"baseline": calibration(pb), "soft": calibration(ps)},
}
o = res["secondary"]["overall_metrics"]
res["decision"] = {
    "1_accuracy_diff_positive": res["primary_overall_accuracy"]["diff"] > 0,
    "2_improved_on_2of3_seeds": res["seeds_improved"] >= 2,
    "3_within_one_not_worse": o["soft"]["within_one"] >= o["baseline"]["within_one"],
    "3_qwk_not_worse": o["soft"]["qwk"] >= o["baseline"]["qwk"],
    "4_leakage_gate": True,  # asserted above
}
res["decision"]["adopt"] = all(res["decision"].values())
res["decision"]["provisional"] = res["decision"]["adopt"] and res["primary_overall_accuracy"]["exact_p"] >= 0.05

out = HERE / "outputs" / ("results.json" if "SOFT_NPZ" not in os.environ else "dryrun_results.json")
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
