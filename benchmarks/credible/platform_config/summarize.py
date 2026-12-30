"""Summarize the web platform's default configuration (hashing 256 d + linear proxy).

    python summarize.py results > summary.json

Reference strategy ("random") shares the draws, so every difference is paired.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import boot_ci, labels_to_reach  # noqa: E402


def main(root):
    rng = np.random.default_rng(0)
    out = {}
    for ds_dir in sorted(Path(root).iterdir()):
        draws = [json.loads(f.read_text()) for f in sorted(ds_dir.glob("draw*.json"))]
        n = np.array(draws[0]["n_labels"])
        curve = {s: np.array([d["curves"][s] for d in draws]) for s in draws[0]["curves"]}
        auc = {s: c.mean(axis=1) for s, c in curve.items()}
        diff = auc["valora_platform"] - auc["random"]
        lo, hi = boot_ci(diff, rng)
        need = labels_to_reach(n, curve["valora_platform"].mean(axis=0),
                               curve["random"].mean(axis=0)[-1])
        out[ds_dir.name] = {
            "draws": len(draws),
            "auc_platform": float(auc["valora_platform"].mean()),
            "auc_random": float(auc["random"].mean()),
            "auc_diff": float(diff.mean()), "lo": lo, "hi": hi,
            "saving_pct": None if np.isnan(need) else round(100 * (1 - need / n[-1]), 1),
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
