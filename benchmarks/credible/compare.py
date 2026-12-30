"""Paired AUC comparison of strategies against references.  python compare.py DIR CAND REF..."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import boot_ci  # noqa: E402


def main(root, cands, refs):
    rng = np.random.default_rng(0)
    for ds_dir in sorted(Path(root).iterdir()):
        draws = [json.loads(f.read_text()) for f in sorted(ds_dir.glob("draw*.json"))]
        auc = lambda s: np.array([np.mean(d["curves"][s]) for d in draws])  # noqa: E731
        print(f"== {ds_dir.name} ({len(draws)} draws)")
        for c in cands:
            line = f"  {c:20s} AUC {auc(c).mean():.4f}"
            for r in refs:
                diff = auc(c) - auc(r)
                lo, hi = boot_ci(diff, rng)
                line += f" | vs {r}: {diff.mean():+.4f} [{lo:+.4f},{hi:+.4f}]"
            print(line)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3:])
