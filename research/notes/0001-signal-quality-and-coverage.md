# 0001 — Signal quality, coverage, and what actually drives selection

**Status:** results recorded · 2026-10
**Question:** when the pool is duplicate-heavy, which signals and which selection objective actually
improve a downstream model at a small labelling budget?

## Setup

`benchmarks/run_selection.py` and `benchmarks/derisk_proxy.py`.

- Pool: 6 000 examples, 16-d, 50% near-duplicates of three easy prototypes, 30% boundary examples,
  20% generic. True rule `y = x1 > -0.5`. Test set i.i.d. from the same mixture.
- Budget: 5% of the pool, on top of a 60-example random seed. 5 seeds, paired across strategies.
- Downstream model: standardized logistic regression.
- Value signals: `difficulty` (proxy uncertainty), `representativeness` (k-NN density),
  `label_noise` (unavailable in the seed-only active setting).
- Proxy: `linear` (logistic regression) vs `knn` — two very different reliability regimes.

## Result 1 — proxy quality flips which single signal wins

Test accuracy, mean over 5 seeds (`benchmarks/results/`, `benchmarks/results_knn/`):

| strategy | strong proxy (linear) | weak proxy (knn) |
|---|---|---|
| random | 0.9550 | 0.9550 |
| diversity (coverage only) | 0.9733 | 0.9733 |
| uncertainty only | **0.9822** | 0.8942 |
| value (top-k) | 0.9593 | 0.9165 |
| valora (value + coverage) | 0.9765 | 0.9605 |
| valora std | 0.0055 | **0.0039** |

`uncertainty` is the best strategy with a strong proxy and **below random** with a weak one.
Coverage is stable (0.9733 in both). valora lands second in both regimes and has the **lowest
variance of any strategy in both**.

## Result 2 — representativeness anti-correlates with true value

`derisk_proxy.py` measures the Spearman correlation between each signal and the true leave-one-out
value of an example (change in test accuracy when it is added to the seed). Mean over 3 seeds:

| signal | rho |
|---|---|
| difficulty | **+0.1815** |
| value (combined, current weights) | +0.1718 |
| representativeness | **−0.1813** |

Density is the *wrong* prior when the pool contains redundant clusters: the densest examples are
precisely the easy, duplicated ones. This is why the default `representativeness` weight is small
(0.15); it remains available for pools without redundancy.

## Interpretation

- The value score is only as good as its proxy. A mismatch between proxy and target family can turn
  the best signal into the worst.
- Covering the embedding space is the most *robust* objective; value signals add information when
  the proxy is trustworthy.
- Combining a value term with a strong coverage term yields a strategy that is never the worst, and
  the most stable — the intended property for a default.

## Next steps

- **Adaptive weighting:** set the value/coverage trade-off from measured proxy reliability
  (e.g. proxy holdout accuracy on the seed) instead of a fixed hyper-parameter.
- Replace the density signal with a redundancy-aware representativeness (e.g. coverage gain).
- Test on real text with `[nlp]` fine-tuning (`benchmarks/tasks.py::make_hf_task`) rather than the
  synthetic task.
