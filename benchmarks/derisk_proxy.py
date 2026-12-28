"""De-risk the value score: does the cheap proxy agree with true example value?

True value is measured by leave-one-out retraining on a small pool: retrain the
downstream model with and without each example and record the change in test
accuracy. We then correlate that with each valora signal. A low correlation is a
red flag to fix the signals before building on them.

Usage:
    python benchmarks/derisk_proxy.py --n 800 --seeds 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tasks import make_synthetic_pool, train_eval  # noqa: E402

from valora import ValueEstimator  # noqa: E402


def loo_true_value(X, y, X_te, y_te, seed_idx, candidates, seed):
    """Change in test accuracy when each candidate is added to the seed set."""
    base = train_eval(X[seed_idx], y[seed_idx], X_te, y_te, seed=seed)
    values = np.empty(len(candidates), dtype=np.float64)
    for row, idx in enumerate(candidates):
        train_idx = np.append(seed_idx, idx)
        values[row] = train_eval(X[train_idx], y[train_idx], X_te, y_te, seed=seed) - base
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=800)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--seed-size", type=int, default=40)
    parser.add_argument("--sample", type=int, default=120, help="candidates to probe (LOO is O(n))")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--proxy", choices=["linear", "knn"], default="linear")
    args = parser.parse_args(argv)

    correlations: dict[str, list[float]] = {}
    for rep in range(args.seeds):
        X, y, X_te, y_te, _ = make_synthetic_pool(n=args.n, dim=args.dim, seed=rep)
        rng = np.random.default_rng(2000 + rep)
        seed_idx = rng.choice(len(X), size=args.seed_size, replace=False)
        rest = np.setdiff1d(np.arange(len(X)), seed_idx)
        candidates = rng.choice(rest, size=min(args.sample, len(rest)), replace=False)

        est = ValueEstimator(proxy=args.proxy)
        signals = est.compute_signals(X, labels=y, seed_idx=seed_idx, label_coverage="seed_only")
        true = loo_true_value(X, y, X_te, y_te, seed_idx, candidates, rep)

        for name, sig in signals.items():
            rho = spearmanr(sig[candidates], true).correlation
            correlations.setdefault(name, []).append(0.0 if np.isnan(rho) else float(rho))
        rho = spearmanr(est.score(
            X, labels=y, seed_idx=seed_idx, label_coverage="seed_only"
        )[candidates], true).correlation
        correlations.setdefault("value(combined)", []).append(0.0 if np.isnan(rho) else float(rho))

    print(f"\nSpearman correlation with true LOO value (mean over {args.seeds} seeds, "
          f"proxy={args.proxy}):")
    print(f"{'signal':<20}{'rho':>10}")
    for name, rhos in sorted(correlations.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"{name:<20}{np.mean(rhos):>10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
