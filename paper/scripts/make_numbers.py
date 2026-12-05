"""Every number and figure in the paper, computed from saved experiment outputs.

Usage (repo root): buck-env/Scripts/python.exe paper/scripts/make_numbers.py
Writes paper/numbers.json and paper/figures/*.pdf. Never decodes an image.
"""
import glob, importlib.util, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
FIG = PAPER / "figures"
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark.metrics import ordinal_metrics
from buck.benchmark.data import load_or_create_holdout

EXP = ROOT / "experiments"
spec = importlib.util.spec_from_file_location("o", EXP / "2026-11-26_ir_routing/oof.py")
o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)
records, ages, labels, groups, dev_idx, folds = o.split()
test_idx = np.flatnonzero(load_or_create_holdout(records, groups, o.MANIFEST, seed=1337))
B = np.load(EXP / "2026-11-26_ir_routing/outputs/baseline.npz")
y = B["labels"]
N = {}
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})


def r(x, k=3):
    return round(float(x), k)


def mets(t, p):
    return {k: r(v) for k, v in ordinal_metrics(t, p, ages).items() if k != "n"}


def cluster_ci(ok, g, n=10_000, seed=0):
    ug = np.unique(g)
    sums = np.array([ok[g == u].sum() for u in ug]); cnt = np.array([(g == u).sum() for u in ug])
    d = np.random.default_rng(seed).integers(0, len(ug), (n, len(ug)))
    b = sums[d].sum(1) / cnt[d].sum(1)
    return [r(np.percentile(b, 2.5)), r(np.percentile(b, 97.5))]


# ---- data
ch = np.array([x.channel for x in records])
sizes = np.bincount(np.unique(groups, return_inverse=True)[1])
N["data"] = {"images": len(records), "animals": int(len(np.unique(groups))),
             "multi_image_animals": int((sizes > 1).sum()), "images_in_multi": int(sizes[sizes > 1].sum()),
             "dev": len(dev_idx), "test": len(test_idx),
             "ir_total": int((ch == "grayscale").sum()), "ir_dev": int((ch[dev_idx] == "grayscale").sum()),
             "ir_test": int((ch[test_idx] == "grayscale").sum()),
             "class_counts_dev": np.bincount(labels[dev_idx]).tolist(),
             "class_counts_test": np.bincount(labels[test_idx]).tolist(), "class_ages": ages,
             "collected_range": [min(x.collected for x in records), max(x.collected for x in records)]}

# ---- architecture selection (5-fold CV, 3 seeds, dev pool)
rows = {}
for f in glob.glob(str(ROOT / "benchmark_runs/nda_dino_yolo/selection/*/results.json")):
    j = json.load(open(f)); l = j["leaderboard"][0]
    rows.setdefault(l["model"], []).append({k: l[f"cv_{k}"] for k in ("accuracy", "within_one", "qwk", "mae_years")} |
                                           {"size": l["input_size"], "minutes": l["minutes"]})
sel = {}
for m, v in rows.items():
    sel[m] = {k: [r(np.mean([x[k] for x in v])), r(np.std([x[k] for x in v], ddof=1))]
              for k in ("accuracy", "within_one", "qwk", "mae_years")} | {"size": v[0]["size"], "seeds": len(v)}
N["selection"] = dict(sorted(sel.items(), key=lambda kv: -kv[1]["qwk"][0]))

# ---- final model: 10-fold OOF (3 seeds) and locked test
pe = B["oof"].mean(0); pred = pe.argmax(1)
N["oof"] = {"per_seed": {str(s): mets(y, B["oof"][i].argmax(1)) for i, s in enumerate((42, 43, 44))},
            "ensemble": mets(y, pred), "ensemble_acc_ci": cluster_ci((pred == y).astype(float), B["groups"]),
            "ir": mets(y[B["channels"] == "grayscale"], pred[B["channels"] == "grayscale"]),
            "colour": mets(y[B["channels"] == "color"], pred[B["channels"] == "color"])}
gaps = [json.load(open(ROOT / f"benchmark_runs/nda_dino_yolo/final/vit_base_dinov3_s{s}/results.json"))
        ["leaderboard"][0]["selection_gap"] for s in (42, 43, 44)]
N["best_epoch_selection_gap_qwk"] = [r(g) for g in gaps]
rep = json.load(open(ROOT / "benchmark_runs/nda_dino_yolo/locked_test_report.json"))
pt, yt = np.array(rep["predictions"]), labels[test_idx]
irt = ch[test_idx] == "grayscale"
N["test"] = {"metrics": mets(yt, pt), "acc_ci": cluster_ci((pt == yt).astype(float), groups[test_idx]),
             "ir_acc": r((pt[irt] == yt[irt]).mean()), "colour_acc": r((pt[~irt] == yt[~irt]).mean()),
             "n_models": rep["n_models_averaged"], "read_on": rep["created"]}
N["majority_floor_dev"] = r(np.bincount(y).max() / len(y))

# ---- humans (NDA weekly poll) vs model on the voted dev images
V = np.load(EXP / "2026-12-01_soft_labels/outputs/votes_snapshot.npz")
vote = {f: t for f, t, h in zip(V["files"], V["targets"], V["has_vote"]) if h}
vi = np.array([i for i, f in enumerate(B["files"]) if f in vote])
T = np.array([vote[B["files"][i]] for i in vi])
N["humans"] = {"n": len(vi), "plurality_acc": r((T.argmax(1) == y[vi]).mean()),
               "plurality_within_one": r((abs(T.argmax(1) - y[vi]) <= 1).mean()),
               "mean_voter_acc": r(T[np.arange(len(vi)), y[vi]].mean()),
               "mean_voter_within_one": r(np.mean([T[k, max(0, y[i] - 1):y[i] + 2].sum() for k, i in enumerate(vi)])),
               "model_acc": r((pred[vi] == y[vi]).mean()), "model_within_one": r((abs(pred[vi] - y[vi]) <= 1).mean()),
               "plurality_minus_label": {str(k): int(v) for k, v in zip(*np.unique(T.argmax(1) - y[vi], return_counts=True))},
               "ir_among": int((B["channels"][vi] == "grayscale").sum())}

# ---- pre-registered follow-ups
def load(p):
    return json.load(open(EXP / p))
g = load("2026-11-26_ir_routing/outputs/results.json")
b5 = load("2026-11-26_ir_effnet_b5/outputs/results.json")
sl = load("2026-12-01_soft_labels/outputs/results.json")
N["prereg"] = {"ir_routing_gray": g, "ir_effnet_b5": {k: b5[k] for k in ("primary_confirmatory_ir", "per_seed_confirmatory", "decision")}
               | {"b5_alone": b5["secondary"]["b5_alone_overall_descriptive"]},
               "soft_labels": {k: sl[k] for k in ("primary_overall_accuracy", "per_seed", "decision")}
               | {"calibration": sl["secondary"]["calibration"], "overall": sl["secondary"]["overall_metrics"]}}

# ---- split inflation (if finished)
il = EXP / "2026-12-02_split_inflation/outputs/image_level.npz"
if il.exists():
    I = np.load(il); assert (I["files"] == B["files"]).all()
    pi = I["oof"].mean(0).argmax(1)
    multi = np.isin(B["groups"], np.unique(B["groups"])[np.bincount(np.unique(B["groups"], return_inverse=True)[1]) > 1])
    N["inflation"] = {"image_level": mets(y, pi), "animal_level": mets(y, pred),
                      "per_seed_image_level": [r((I["oof"][s].argmax(1) == y).mean()) for s in range(3)],
                      "multi_n": int(multi.sum()),
                      "multi": {"image": r((pi == y)[multi].mean()), "animal": r((pred == y)[multi].mean())},
                      "single": {"image": r((pi == y)[~multi].mean()), "animal": r((pred == y)[~multi].mean())},
                      "straddling_animals": int(I["straddling_animals"])}

# ---- figures
def confusion(t, p):
    c = np.zeros((5, 5)); np.add.at(c, (t, p), 1)
    return c / c.sum(1, keepdims=True)


fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9))
for a, (t, p, title) in zip(ax, [(y, pred, f"Development, out-of-fold (n={len(y)})"),
                                  (yt, pt, f"Locked test, read once (n={len(yt)})")]):
    c = confusion(t, p); a.imshow(c, cmap="Greens", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            a.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if c[i, j] > .55 else "black")
    a.set_xticks(range(5), ages); a.set_yticks(range(5), ages); a.set_title(title, fontsize=8.5)
    a.set_xlabel("Predicted age class (yr)"); a.set_ylabel("Reference age class (yr)")
fig.savefig(FIG / "confusion.pdf"); plt.close(fig)

S = np.load(EXP / "2026-12-01_soft_labels/outputs/soft.npz")
fig, a = plt.subplots(figsize=(3.2, 3.0))
for p, lab, mk in [(pe, "one-hot targets", "o"), (S["oof"].mean(0), "vote-share targets", "s")]:
    conf, ok = p.max(1), p.argmax(1) == y
    edges = np.linspace(0.2, 1, 9); idx = np.clip(np.digitize(conf, edges) - 1, 0, 7)
    xs = [conf[idx == k].mean() for k in range(8) if (idx == k).sum() >= 5]
    ys = [ok[idx == k].mean() for k in range(8) if (idx == k).sum() >= 5]
    a.plot(xs, ys, marker=mk, ms=4, label=lab)
a.plot([0.2, 1], [0.2, 1], "k--", lw=0.8); a.set_xlabel("Mean predicted confidence"); a.set_ylabel("Observed agreement")
a.legend(frameon=False, fontsize=7.5); fig.savefig(FIG / "reliability.pdf"); plt.close(fig)

fig, a = plt.subplots(figsize=(4.6, 2.6))
names = list(N["selection"])
for k, m in enumerate(names):
    v = rows[m]; a.scatter([x["qwk"] for x in v], [k] * len(v), s=14, color="0.5")
    a.errorbar(N["selection"][m]["qwk"][0], k, xerr=N["selection"][m]["qwk"][1], fmt="D", color="C0", ms=5)
a.set_yticks(range(len(names)), names); a.invert_yaxis(); a.set_xlabel("5-fold CV QWK (grey: seeds; blue: mean ± SD)")
fig.savefig(FIG / "selection.pdf"); plt.close(fig)

(PAPER / "numbers.json").write_text(json.dumps(N, indent=1))

# ---- LaTeX macros: the paper text uses only these, never hand-typed numbers
def pc(x):
    return f"{100 * x:.1f}"


def f3(x):
    return f"{x:.3f}"


D, O, Te, H = N["data"], N["oof"], N["test"], N["humans"]
P = N["prereg"]; gr = P["ir_routing_gray"]; b5 = P["ir_effnet_b5"]; sl = P["soft_labels"]
M = {
    "nImages": D["images"], "nAnimals": D["animals"], "nMultiAnimals": D["multi_image_animals"],
    "nMultiImages": D["images_in_multi"], "nDev": D["dev"], "nTest": D["test"], "nIR": D["ir_total"],
    "nIRdev": D["ir_dev"], "nIRtest": D["ir_test"], "nColourDev": D["dev"] - D["ir_dev"],
    "oofAcc": pc(O["ensemble"]["accuracy"]), "oofAccLo": pc(O["ensemble_acc_ci"][0]), "oofAccHi": pc(O["ensemble_acc_ci"][1]),
    "oofWone": pc(O["ensemble"]["within_one"]), "oofQWK": f3(O["ensemble"]["qwk"]), "oofMAE": f"{O['ensemble']['mae_years']:.2f}",
    "oofMacroF": f3(O["ensemble"]["macro_f1"]),
    "oofAccSA": pc(O["per_seed"]["42"]["accuracy"]), "oofAccSB": pc(O["per_seed"]["43"]["accuracy"]), "oofAccSC": pc(O["per_seed"]["44"]["accuracy"]),
    "oofIRAcc": pc(O["ir"]["accuracy"]), "oofColourAcc": pc(O["colour"]["accuracy"]),
    "oofIRWone": pc(O["ir"]["within_one"]), "oofColourWone": pc(O["colour"]["within_one"]),
    "testAcc": pc(Te["metrics"]["accuracy"]), "testAccLo": pc(Te["acc_ci"][0]), "testAccHi": pc(Te["acc_ci"][1]),
    "testWone": pc(Te["metrics"]["within_one"]), "testQWK": f3(Te["metrics"]["qwk"]), "testMAE": f"{Te['metrics']['mae_years']:.2f}",
    "testIRAcc": pc(Te["ir_acc"]), "testColourAcc": pc(Te["colour_acc"]),
    "floorAcc": pc(N["majority_floor_dev"]),
    "gapMin": f3(min(N["best_epoch_selection_gap_qwk"])), "gapMax": f3(max(N["best_epoch_selection_gap_qwk"])),
    "humN": H["n"], "humIR": H["ir_among"], "humPlur": pc(H["plurality_acc"]), "humPlurWone": pc(H["plurality_within_one"]),
    "humVoter": pc(H["mean_voter_acc"]), "humVoterWone": pc(H["mean_voter_within_one"]),
    "humModel": pc(H["model_acc"]), "humModelWone": pc(H["model_within_one"]),
    "humPlurYounger": H["plurality_minus_label"].get("-1", 0) + H["plurality_minus_label"].get("-2", 0),
    "humPlurOlder": H["plurality_minus_label"].get("1", 0),
    # pre-registered follow-ups
    "grayIRBase": pc(gr["primary_ir"]["baseline"]["accuracy"]), "grayIRNew": pc(gr["primary_ir"]["routed"]["accuracy"]),
    "grayIRp": f"{gr['primary_ir']['mcnemar']['exact_p']:.2f}",
    "grayIRLo": pc(gr["primary_ir"]["cluster_bootstrap"]["ci95"][0]), "grayIRHi": pc(gr["primary_ir"]["cluster_bootstrap"]["ci95"][1]),
    "graySeeds": gr["seeds_ir_improved"],
    "grayColourBase": pc(gr["gray_arm_on_color_descriptive"]["baseline"]["accuracy"]),
    "grayColourNew": pc(gr["gray_arm_on_color_descriptive"]["gray"]["accuracy"]),
    "bfConfBase": pc(b5["primary_confirmatory_ir"]["baseline_acc"]), "bfConfNew": pc(b5["primary_confirmatory_ir"]["new_acc"]),
    "bfConfp": f"{b5['primary_confirmatory_ir']['exact_p']:.2f}",
    "bfSeeds": sum(v["b5"] > v["baseline"] for v in b5["per_seed_confirmatory"].values()),
    "bfAloneAcc": pc(b5["b5_alone"]["metrics"]["accuracy"]), "bfAloneQWK": f3(b5["b5_alone"]["metrics"]["qwk"]),
    "slAccBase": pc(sl["primary_overall_accuracy"]["baseline_acc"]), "slAccNew": pc(sl["primary_overall_accuracy"]["soft_acc"]),
    "slp": f"{sl['primary_overall_accuracy']['exact_p']:.2f}",
    "slLo": pc(sl["primary_overall_accuracy"]["ci95"][0]), "slHi": pc(sl["primary_overall_accuracy"]["ci95"][1]),
    "slSeeds": sum(v["soft"] > v["baseline"] for v in sl["per_seed"].values()),
    "slQWKBase": f3(sl["overall"]["baseline"]["qwk"]), "slQWKNew": f3(sl["overall"]["soft"]["qwk"]),
    "slECEBase": f3(sl["calibration"]["baseline"]["ece"]), "slECENew": f3(sl["calibration"]["soft"]["ece"]),
    "slNLLBase": f3(sl["calibration"]["baseline"]["nll"]), "slNLLNew": f3(sl["calibration"]["soft"]["nll"]),
    "slConfBase": pc(sl["calibration"]["baseline"]["mean_confidence"]), "slConfNew": pc(sl["calibration"]["soft"]["mean_confidence"]),
    "selViT": f3(N["selection"]["vit_base_dinov3"]["qwk"][0]), "selCNV": f3(N["selection"]["convnextv2_tiny"]["qwk"][0]),
    **{f"leak{name}{side}": f3(json.load(open(EXP / path))[key])
       for name, path in (("Base", "2026-11-26_ir_routing/outputs/baseline_gates.json"),
                          ("Gray", "2026-11-26_ir_routing/outputs/gray_gates.json"),
                          ("Bfive", "2026-11-26_ir_effnet_b5/outputs/b5_gates.json"),
                          ("Soft", "2026-12-01_soft_labels/outputs/soft_gates.json"))
       for side, key in (("Own", "leak_own_fold"), ("Other", "leak_other_folds"))},
    # Masking experiment, 2026-09-28: src/buck/benchmark/README.md "Resolved by masking"
    # (convnextv2_tiny, 3 seeds, 229 dev images of an earlier corpus version; not re-run on the pinned corpus).
    "maskN": 229, "maskControl": "66.3", "maskDeer": "65.3", "maskBackground": "48.9", "maskFloor": "24.0",
    "maskControlQWK": "0.746", "maskDeerQWK": "0.707", "maskBackgroundQWK": "0.348",
}
if "inflation" in N:
    I = N["inflation"]
    M.update({"inflImgAcc": pc(I["image_level"]["accuracy"]), "inflAniAcc": pc(I["animal_level"]["accuracy"]),
              "inflImgQWK": f3(I["image_level"]["qwk"]), "inflMultiImg": pc(I["multi"]["image"]),
              "inflMultiAni": pc(I["multi"]["animal"]), "inflSingleImg": pc(I["single"]["image"]),
              "inflSingleAni": pc(I["single"]["animal"]), "inflStraddle": I["straddling_animals"],
              "inflMultiN": I["multi_n"]})
    R = json.load(open(EXP / "2026-12-02_split_inflation/outputs/results.json"))
    M.update({"inflDiff": f"{100 * R['all']['diff']:.1f}", "inflAllP": f"{R['all']['p']:.2f}",
              "inflAllLo": f"{100 * R['all']['ci95'][0]:.1f}", "inflAllHi": f"{100 * R['all']['ci95'][1]:.1f}",
              "inflMultiDiff": f"{100 * R['multi']['diff']:.1f}", "inflMultiP": f"{R['multi']['p']:.3f}",
              "inflMultiFlip": R['multi']['only_image_right'], "inflMultiAnimals": R["multi_animals_in_dev"],
              "inflMultiShare": f"{100 * R['multi']['n'] / R['all']['n']:.0f}"})
else:
    M.update({k: r"\textbf{??}" for k in ("inflImgAcc", "inflAniAcc", "inflImgQWK", "inflMultiImg", "inflMultiAni",
                                         "inflSingleImg", "inflSingleAni", "inflStraddle")})
# Label-source check, experiments/2026-12-03_extra_sources (pre-registered; non-NDA images never enter other analyses)
LS = json.load(open(EXP / "2026-12-03_extra_sources/outputs/results.json"))
LSman = json.load(open(EXP / "2026-12-03_extra_sources/outputs/extra_manifest.json"))
M.update({"lsN": LSman["n_kept"],
          "lsSources": len({d["source"] for d in LSman["images"] if not d["excluded"]}),
          "lsRev": pc(LS["reverse"]["all"]["accuracy"]), "lsRevWone": pc(LS["reverse"]["all"]["within_one"]),
          "lsOnly": pc(LS["only"]["primary"]["arm_acc"]), "lsOnlyWone": pc(LS["only"]["metrics"]["all"]["within_one"]),
          "lsPlus": pc(LS["plus"]["primary"]["arm_acc"]), "lsPlusP": f"{LS['plus']['primary']['exact_p']:.2f}"})
tex = "% Generated by paper/scripts/make_numbers.py -- do not edit by hand.\n" + "".join(
    f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())
(PAPER / "tmlr" / "numbers.tex").write_text(tex)
print(json.dumps({k: v for k, v in N.items() if k not in ("prereg", "selection")}, indent=1))
print(json.dumps(N["selection"], indent=1))
