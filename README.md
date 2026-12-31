# valora

[![CI](https://github.com/dkd82/valora/actions/workflows/ci.yml/badge.svg)](https://github.com/dkd82/valora/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/valora-dc.svg)](https://pypi.org/project/valora-dc/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**Data value for the LLM / agent era.**

An open-source Python library for *embedding-based example valuation*: estimate how much each
unlabeled example is worth labelling, keeping, or removing, **without retraining the target
model**.

```bash
pip install valora-dc
```

One primitive, a per-example **value score**, composes into reusable building blocks across the
data-centric lifecycle, from active learning to dataset curation.

---

## The primitive

An example's value is estimated from **embeddings** plus a **cheap proxy** classifier. No target
model is trained during selection, so valuation stays cheap enough to run *before* any fine-tuning,
on CPU or a single GPU.

Three signals are combined into a single score in `[0, 1]`:

| Signal | High value means | Needs labels? |
|---|---|---|
| `difficulty` | the proxy is unsure or wrong (boundary / informative) | seed labels only |
| `representativeness` | the example sits in a dense region of the pool | no |
| `label_noise` | the neighborhood disagrees with the label (likely mislabeled) | full labels |

Selection then spends a budget on a batch that is **informative *and* diverse**, by maximizing a
monotone submodular objective (value + facility-location coverage), so the batch is not a pile of
near-duplicates.

## API documentation

Full module reference, generated from the docstrings with pdoc:

- [Documentation hub](https://valora.optidata-services.com/library)
- [embed.py](https://valora.optidata-services.com/library-docs/valora/embed.html): embedders and `Embedder` interface.
- [signals.py](https://valora.optidata-services.com/library-docs/valora/signals.html): representativeness, difficulty and label noise.
- [value.py](https://valora.optidata-services.com/library-docs/valora/value.html): `ValueEstimator` and signal weighting.
- [select.py](https://valora.optidata-services.com/library-docs/valora/select.html): budgeted selection strategies.
- [dedupe.py](https://valora.optidata-services.com/library-docs/valora/dedupe.html): semantic deduplication.
- [pipeline.py](https://valora.optidata-services.com/library-docs/valora/pipeline.html): end-to-end pipeline and serialization.

Rebuild the HTML locally with:

```bash
./scripts/build_docs.sh /tmp/valora-docs
```

## Quickstart

Self-contained: copy, paste, run (no download, no GPU). It is executed by the test suite, so it
cannot drift from the code.

```python
from valora import HashingEmbedder, ValueEstimator, ValueSelectionPipeline

topics = ["reset my password", "refund my order", "card declined", "track my parcel"]
texts = [f"{topics[i % 4]} please, case {i}" for i in range(400)]
labels = [i % 4 for i in range(400)]
seed_idx = list(range(8))  # a few labeled examples to start from

pipeline = ValueSelectionPipeline(HashingEmbedder(dim=256), ValueEstimator(), budget=0.05)
result = pipeline.run(texts, labels=labels, seed_idx=seed_idx, label_coverage="seed_only")
print([texts[i] for i in result.selected])  # the 5% worth labeling first
```

On real text, replace `HashingEmbedder` with `SentenceTransformerEmbedder()` (multilingual
e5-base, needs `pip install "valora-dc[embed]"`). Measured results and when a simpler method is
enough: [`benchmarks/credible/RESULTS.md`](benchmarks/credible/RESULTS.md).

Two modes:

- **Active learning** (`label_coverage="seed_only"`): only a small seed is labeled; the pool is
  unlabeled. `difficulty` comes from proxy uncertainty.
- **Curation** (`label_coverage="full"`): all labels are known; `difficulty` and `label_noise`
  surface hard and suspicious examples.

Building blocks can also be used on their own:

```python
from valora import select, dedupe, representativeness, difficulty, label_noise

scores = estimator.score(X, labels=y, seed_idx=seed_idx, label_coverage="seed_only")
keep = dedupe(X, threshold=0.98, scores=scores)
batch = select(scores, X, budget=0.05, strategy="facility_location", candidates=keep)
```

### Uncertainty first, then diversity (opt-in)

If you already train a model on a few labels, `select_uncertainty_diversity` keeps the examples on
which that model is most uncertain, then picks a diverse batch among them. It is the
`mix_unc_div` strategy of the credible benchmark; nothing else in valora calls it and the defaults
are unchanged.

```python
from valora import select_uncertainty_diversity

proba = model.predict_proba(X_features)            # shape (n, n_classes), aligned with X
batch = select_uncertainty_diversity(proba, X, budget=50, already_selected=labeled_idx)
```

Its measured results, including where it brings nothing (French tweets), are in
[`benchmarks/credible/RESULTS.md`](benchmarks/credible/RESULTS.md).

## Does it work? (reproducible)

```bash
python benchmarks/run_selection.py --n 6000 --budget 0.05 --seeds 5
```

Paired protocol, 5 seeds, 5% labelling budget, 60-example seed, downstream linear model, pool with
many near-duplicate easy examples plus informative boundary examples; test set i.i.d. from the same
mixture. Test accuracy (mean over seeds):

**Strong proxy (logistic-regression proxy matches the downstream family):**

| strategy | mean | std | Δ vs random | win rate |
|---|---|---|---|---|
| random | 0.9550 | 0.0124 | n/a | n/a |
| diversity (coverage only) | 0.9733 | 0.0070 | +0.0183 | 1.00 |
| uncertainty only | 0.9822 | 0.0058 | +0.0272 | 1.00 |
| value (top-k, no diversity) | 0.9593 | 0.0154 | +0.0043 | 0.60 |
| **valora (value + coverage)** | **0.9765** | **0.0055** | **+0.0215** | **0.80** |

**Weak proxy (k-NN proxy, mismatched with the downstream model):**

| strategy | mean | std | Δ vs random | win rate |
|---|---|---|---|---|
| random | 0.9550 | 0.0124 | n/a | n/a |
| diversity (coverage only) | 0.9733 | 0.0070 | +0.0183 | 1.00 |
| uncertainty only | 0.8942 | 0.0227 | −0.0608 | 0.00 |
| value (top-k, no diversity) | 0.9165 | 0.0259 | −0.0385 | 0.20 |
| **valora (value + coverage)** | **0.9605** | **0.0039** | **+0.0055** | **0.80** |

Raw artifacts: `benchmarks/results/` and `benchmarks/results_knn/`.

These tables are synthetic. For measurements on five public text datasets (20 paired draws, confidence
intervals, simple baselines included), see [`benchmarks/credible/RESULTS.md`](benchmarks/credible/RESULTS.md)
and, in French, [when to use Valora and when not to](docs/quand-utiliser-valora.md).

**Findings** (documented in `research/`):

1. Value-based selection beats random in both regimes (the core claim), with an 80% win rate.
2. `representativeness` (density) **anti-correlates** with true example value on duplicate-heavy
   pools (Spearman −0.18, see `benchmarks/derisk_proxy.py`): it rewards the easy redundant cluster.
   Its default weight is therefore small, and it remains a tunable signal.

## Design principles

- **Modality-agnostic**: every block works on any embeddings (text, image, tabular, multimodal).
- **Model-agnostic**: valuation never trains the target model ("value without retraining").
- **Pluggable**: any embedder and any proxy can be swapped through standard APIs.
- **Memory-bounded**: greedy selection streams similarity rows and only materializes the full
  matrix when it fits a configurable budget.
- **Serializable**: `ValueSelectionPipeline.to_dict() / from_dict()` round-trip a configured
  pipeline.

## Repository layout

```
src/valora/     embed.py  signals.py  value.py  select.py  dedupe.py  pipeline.py
benchmarks/     run_selection.py  sweep.py  derisk_proxy.py  tasks.py  results/
research/       open lab: ideas, findings, plans
examples/       notebooks
tests/          pytest suite
```

## Optional extras

```bash
pip install "valora-dc[embed]"   # sentence-transformers embedder
pip install "valora-dc[nlp]"     # real HF fine-tuning task for the benchmark
pip install "valora-dc[dev]"     # pytest, ruff
```

## License

Apache-2.0.
