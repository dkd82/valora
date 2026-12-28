"""Sweep value-score signal weights and the value/coverage trade-off.

Usage:
    python benchmarks/sweep.py --n 4000 --budget 0.05 --seeds 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_selection import run_experiment  # noqa: E402

CONFIGS = [
    ("default (0.60/0.15/0.25), cw2",
     {"difficulty": 0.60, "representativeness": 0.15, "label_noise": 0.25}, 1.0, 2.0),
    ("default, cw1",
     {"difficulty": 0.60, "representativeness": 0.15, "label_noise": 0.25}, 1.0, 1.0),
    ("default, cw3",
     {"difficulty": 0.60, "representativeness": 0.15, "label_noise": 0.25}, 1.0, 3.0),
    ("old default (0.40/0.35/0.25), cw2",
     {"difficulty": 0.40, "representativeness": 0.35, "label_noise": 0.25}, 1.0, 2.0),
    ("repr-heavy (0.40/0.50/0.10), cw2",
     {"difficulty": 0.40, "representativeness": 0.50, "label_noise": 0.10}, 1.0, 2.0),
    ("diff-only, cw2",
     {"difficulty": 1.0}, 1.0, 2.0),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4000)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--seed-size", type=int, default=60)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--proxy", choices=["linear", "knn"], default="linear")
    args = parser.parse_args(argv)

    print(f"{'config':<38}{'valora':>9}{'random':>9}{'diversity':>10}{'uncertainty':>12}")
    for name, weights, vw, cw in CONFIGS:
        res = run_experiment(
            n=args.n, dim=args.dim, budget=args.budget, seed_size=args.seed_size,
            seeds=args.seeds, proxy=args.proxy, weights=weights,
            value_weight=vw, coverage_weight=cw, with_oracle=False, verbose=False,
        )
        s = res["strategies"]
        print(
            f"{name:<38}{s['valora']['mean']:>9.4f}{s['random']['mean']:>9.4f}"
            f"{s['diversity']['mean']:>10.4f}{s['uncertainty']['mean']:>12.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
