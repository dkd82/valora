"""Validation harness: does value-based selection beat random?

Protocol (active learning, paired across strategies):
  1. Build a pool, hold out a boundary-heavy test set.
  2. Label a small random seed.
  3. Spend a fixed budget with each strategy on the *same* seed/pool.
  4. Fine-tune a downstream model on seed + selection, score on the test set.
  5. Repeat over seeds and report mean +- std and the paired win rate vs random.

Run:
    python benchmarks/run_selection.py --n 6000 --budget 0.05 --seeds 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tasks import make_synthetic_pool, train_eval  # noqa: E402

from valora import ValueEstimator, select  # noqa: E402
from valora.select import resolve_budget  # noqa: E402


def _selection(
    strategy: str,
    scores: np.ndarray,
    X: np.ndarray,
    budget: int,
    candidates: np.ndarray,
    random_state: int,
    value_weight: float = 1.0,
    coverage_weight: float = 1.0,
) -> list[int]:
    if strategy == "random":
        return select(np.zeros(len(X)), X, budget, strategy="random",
                      candidates=candidates, random_state=random_state)
    if strategy == "diversity":
        return select(np.zeros(len(X)), X, budget, strategy="facility_location",
                      value_weight=0.0, coverage_weight=1.0,
                      candidates=candidates, random_state=random_state)
    if strategy == "uncertainty":
        return select(scores, X, budget, strategy="value", candidates=candidates)
    if strategy == "value":
        return select(scores, X, budget, strategy="value", candidates=candidates)
    if strategy == "valora":
        return select(scores, X, budget, strategy="facility_location",
                      value_weight=value_weight, coverage_weight=coverage_weight,
                      candidates=candidates, random_state=random_state)
    raise ValueError(f"unknown strategy: {strategy}")


ORDER = ["random", "diversity", "uncertainty", "value", "valora"]


def run_experiment(
    n: int = 6000,
    dim: int = 16,
    budget: float = 0.05,
    seed_size: int = 60,
    seeds: int = 5,
    k: int = 10,
    proxy: str = "linear",
    weights: dict | None = None,
    value_weight: float = 1.0,
    coverage_weight: float = 2.0,
    with_oracle: bool = True,
    verbose: bool = True,
) -> dict:
    per_strategy: dict[str, list[float]] = {s: [] for s in ORDER}
    oracle_accs: list[float] = []

    for rep in range(seeds):
        X, y, X_te, y_te, _ = make_synthetic_pool(n=n, dim=dim, seed=rep)
        N = len(X)
        rng = np.random.default_rng(1000 + rep)
        seed_idx = rng.choice(N, size=min(seed_size, N), replace=False)
        remaining = np.setdiff1d(np.arange(N), seed_idx)
        budget_count = resolve_budget(budget, len(remaining))

        est = ValueEstimator(k=k, proxy=proxy, weights=weights)
        value_scores = est.score(X, labels=y, seed_idx=seed_idx, label_coverage="seed_only")
        diff_scores = est._last_signals["difficulty"]

        for strategy in ORDER:
            scores = diff_scores if strategy == "uncertainty" else value_scores
            chosen = _selection(
                strategy, scores, X, budget_count, remaining, rep,
                value_weight=value_weight, coverage_weight=coverage_weight,
            )
            train_idx = np.concatenate([seed_idx, np.asarray(chosen, dtype=int)])
            acc = train_eval(X[train_idx], y[train_idx], X_te, y_te, seed=rep)
            per_strategy[strategy].append(acc)

        if with_oracle:
            oracle_accs.append(train_eval(X, y, X_te, y_te, seed=rep))

        if verbose:
            line = "  ".join(f"{s}={per_strategy[s][-1]:.3f}" for s in ORDER)
            print(f"[rep {rep + 1}/{seeds}] {line}")

    results = {
        "config": {
            "n": n, "dim": dim, "budget": budget, "seed_size": seed_size,
            "seeds": seeds, "k": k, "proxy": proxy,
            "weights": weights,
            "value_weight": value_weight, "coverage_weight": coverage_weight,
        },
        "strategies": {},
    }
    random_acc = np.asarray(per_strategy["random"])
    for strategy in ORDER:
        acc = np.asarray(per_strategy[strategy])
        entry = {
            "mean": float(acc.mean()),
            "std": float(acc.std()),
            "per_seed": [float(a) for a in acc],
        }
        if strategy != "random":
            diff = acc - random_acc
            entry["delta_vs_random"] = float(diff.mean())
            entry["win_rate_vs_random"] = float(np.mean(diff > 0))
        results["strategies"][strategy] = entry

    if with_oracle:
        results["oracle_mean"] = float(np.mean(oracle_accs))
    return results


def _print_table(results: dict) -> None:
    print("\n=== Results ===")
    print(f"{'strategy':<14}{'mean':>8}{'std':>8}{'delta':>9}{'winrate':>9}")
    for name, e in results["strategies"].items():
        delta = e.get("delta_vs_random", 0.0)
        win = e.get("win_rate_vs_random", 0.0)
        print(f"{name:<14}{e['mean']:>8.4f}{e['std']:>8.4f}{delta:>+9.4f}{win:>9.2f}")
    if "oracle_mean" in results:
        print(f"{'oracle':<14}{results['oracle_mean']:>8.4f}")


def _save(results: dict, out_dir: str | None) -> None:
    if not out_dir:
        return
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    with (out / "selection_results.csv").open("w", encoding="utf-8") as fh:
        fh.write("strategy,mean,std,delta_vs_random,win_rate_vs_random\n")
        for name, e in results["strategies"].items():
            fh.write(
                f"{name},{e['mean']:.6f},{e['std']:.6f},"
                f"{e.get('delta_vs_random', 0.0):.6f},"
                f"{e.get('win_rate_vs_random', 0.0):.6f}\n"
            )

    try:  # optional plot
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = list(results["strategies"].keys())
        means = [results["strategies"][s]["mean"] for s in names]
        stds = [results["strategies"][s]["std"] for s in names]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(names, means, yerr=stds, capsize=4)
        ax.set_ylabel("test accuracy")
        ax.set_title("Selection strategy vs test accuracy")
        fig.tight_layout()
        fig.savefig(out / "selection_results.png", dpi=150)
    except Exception as exc:  # pragma: no cover - plotting is best effort
        print(f"(plot skipped: {exc})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=6000)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--seed-size", type=int, default=60)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--proxy", choices=["linear", "knn"], default="linear")
    parser.add_argument("--weights", type=str, default=None,
                        help="JSON dict of signal weights, e.g. '{\"difficulty\":0.8}'")
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--coverage-weight", type=float, default=2.0)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--no-oracle", action="store_true")
    args = parser.parse_args(argv)

    weights = json.loads(args.weights) if args.weights else None

    results = run_experiment(
        n=args.n, dim=args.dim, budget=args.budget, seed_size=args.seed_size,
        seeds=args.seeds, k=args.k, proxy=args.proxy, weights=weights,
        value_weight=args.value_weight, coverage_weight=args.coverage_weight,
        with_oracle=not args.no_oracle,
    )
    _print_table(results)
    _save(results, args.out)
    if args.out:
        print(f"\nSaved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
