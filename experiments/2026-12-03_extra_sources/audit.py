"""Pin the non-NDA images and audit them for cross-source duplicates (PROTOCOL.md).

Usage (repo root): buck-env/Scripts/python.exe experiments/2026-12-03_extra_sources/audit.py
Writes outputs/extra_manifest.json, outputs/cross_source_pairs.csv, outputs/pairs_sheet.jpg.
"""
import csv, hashlib, json, shutil, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark.data import MAX_AGE, _embed, build_groups, load_records, phash

LIVE = ROOT / "trail cam" / "images" / "squared"
PIN = ROOT / "benchmark_runs" / "extra_sources" / "pinned_images" / "squared"
CACHE = HERE / "outputs" / "embeddings.npz"   # separate from the project cache on purpose
COS, HAM = 0.85, 2
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)

every = load_records(LIVE, sources=tuple(f"{chr(a)}{chr(b)}{chr(c)}" for a in range(65, 91)
                                         for b in range(65, 91) for c in range(65, 91)))
extra_live = [r for r in every if r.source != "NDA"]
nda = [r for r in every if r.source == "NDA"]
print(f"non-NDA {len(extra_live)}, NDA (all live, labelled) {len(nda)}")

if not PIN.exists():
    for r in extra_live:
        dst = PIN / r.channel / Path(r.path).name
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(r.path, dst)
extra = [r for r in load_records(PIN, sources=tuple({r.source for r in extra_live}))]
assert [r.filename for r in extra] == [r.filename for r in extra_live]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(sha(a.path) == sha(b.path) for a, b in zip(extra, extra_live))

# NDA images that are still `xpx` (unlabelled) are also checked: a duplicate of one
# would leak into the prospective log, not into this experiment, but list it anyway.
nda_x = [p for c in ("color", "grayscale") for p in sorted((LIVE / c).glob("*_NDA.png"))
         if "xpx" in p.name.lower()]
from buck.benchmark.data import ImageRecord
nda_all = nda + [ImageRecord(str(p), "", "", "", -1.0, "NDA", p.parent.name) for p in nda_x]

fe, fn = _embed(extra, CACHE, False), _embed(nda_all, CACHE, False)
he, hn = [phash(r.path) for r in extra], [phash(r.path) for r in nda_all]
cos = fe @ fn.T
rows, excluded = [], set()
for i, r in enumerate(extra):
    for j in np.flatnonzero(cos[i] > 0.80):
        ham = int(np.count_nonzero(he[i] != hn[j]))
        hit = cos[i, j] > COS or ham <= HAM
        rows.append(dict(extra=r.filename, nda=nda_all[j].filename, cos=round(float(cos[i, j]), 4),
                         hamming=ham, extra_age=r.age, nda_age=nda_all[j].age, excluded=hit))
        if hit:
            excluded.add(r.filename)
    for j in range(len(nda_all)):   # hash-only matches below the cosine screen
        if cos[i, j] <= 0.80 and np.count_nonzero(he[i] != hn[j]) <= HAM:
            rows.append(dict(extra=r.filename, nda=nda_all[j].filename, cos=round(float(cos[i, j]), 4),
                             hamming=int(np.count_nonzero(he[i] != hn[j])), extra_age=r.age,
                             nda_age=nda_all[j].age, excluded=True)); excluded.add(r.filename)
rows.sort(key=lambda d: -d["cos"])
with open(OUT / "cross_source_pairs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["extra"]); w.writeheader(); w.writerows(rows)

kept = [r for r in extra if r.filename not in excluded]
groups = build_groups(kept, cache_path=CACHE, verbose=False)
manifest = {"cos_threshold": COS, "hamming_threshold": HAM, "n_extra": len(extra),
            "n_excluded": len(excluded), "n_kept": len(kept),
            "kept_animals": int(groups.max() + 1),
            "images": [{"file": r.filename, "channel": r.channel, "source": r.source, "age": r.age,
                        "sha256": sha(r.path), "excluded": r.filename in excluded,
                        "group": (int(groups[kept.index(r)]) if r in kept else None)} for r in extra]}
(OUT / "extra_manifest.json").write_text(json.dumps(manifest, indent=1))

# contact sheet of the top 24 pairs for eyeballing
top = rows[:24]
if top:
    find = {r.filename: r.path for r in extra + nda_all}
    tiles = []
    for d in top:
        a = cv2.resize(cv2.imread(find[d["extra"]]), (160, 160)); b = cv2.resize(cv2.imread(find[d["nda"]]), (160, 160))
        t = np.hstack([a, b]); cv2.putText(t, f"{d['cos']:.3f} h{d['hamming']} {d['extra_age']}/{d['nda_age']}",
                                           (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(OUT / "pairs_sheet.jpg"), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))

ages = np.array([r.age for r in kept])
print(f"excluded {len(excluded)} as cross-source duplicates; kept {len(kept)} in {groups.max() + 1} animal groups")
print("kept age counts:", {a: int((ages == a).sum()) for a in sorted(set(ages))},
      "| channels:", {c: sum(r.channel == c for r in kept) for c in ("color", "grayscale")})
for d in rows[:30]:
    print(d)
