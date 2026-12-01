"""Snapshot the exact vote targets the soft arm will train on, before training."""
import hashlib, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from buck.benchmark.data import DEFAULT_METADATA, drop_rare_classes, load_records, load_vote_targets
recs = drop_rare_classes(load_records(ROOT / "benchmark_runs/ir_routing/pinned_images/squared", ("NDA",), ("color", "grayscale")), 8)
assert len(recs) == 297
ages = sorted({r.age for r in recs})
T, has = load_vote_targets(recs, ages, verbose=False)
sha = hashlib.sha256(Path(DEFAULT_METADATA).read_bytes()).hexdigest()
np.savez_compressed(Path(__file__).parent / "outputs" / "votes_snapshot.npz", targets=T, has_vote=has,
                    files=np.array([r.filename for r in recs]), csv_sha256=sha)
print("images with votes:", int(has.sum()), "csv sha256:", sha)
