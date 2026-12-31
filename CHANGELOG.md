# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-31

No breaking change: every default of 0.2.0 is kept.

### Added

- `select_uncertainty_diversity(proba, X, budget, ...)`: opt-in "uncertainty then diversity" selection
  (`mix_unc_div` of `benchmarks/credible`). No default changes.

### Documentation

- `benchmarks/verifier/`: study of label-error detection ("Vérifier"), with its protocol written
  before the results. **Negative result**: the pre-registered criterion is not met, so no such
  feature ships. See `benchmarks/verifier/results/RESULTS.md`.
- README: removed the "Robustness is the point" finding (lowest variance, top two), which
  `benchmarks/credible/RESULTS.md` does not support.

## [0.2.0] - 2026-12-30

### Breaking changes

- **Default embedding model**: `SentenceTransformerEmbedder()` now loads
  `intfloat/multilingual-e5-base` (multilingual, MIT) instead of `all-MiniLM-L6-v2` (mostly
  English). Embeddings have 768 dimensions instead of 384 and the first call downloads about
  1 GB. Keep the old behaviour with `SentenceTransformerEmbedder("all-MiniLM-L6-v2")`. Measured on
  French and English tuning data in `benchmarks/results_step2/`.
- **`select()` default `coverage_weight` is 2.0** (was 1.0), now identical to the pipeline and the
  platform. Pass `coverage_weight=1.0` to reproduce 0.1.x results from direct calls.
- **`difficulty()` default `proxy` is `"linear"`** (was `"knn"`), now identical to `ValueEstimator`
  and the pipeline. Pass `proxy="knn"` to keep the old behaviour.
- **`ValueSelectionPipeline.run(..., seed_idx=...)` no longer selects seed rows.** Seed examples are
  already labeled: they are excluded from the candidates and counted as covered. 0.1.x could spend
  budget on rows that were already labeled. Results and the number of newly selected rows change
  for pipelines run with a seed. If the seed covers every candidate, a `ValueError` is raised.
- Serialized pipelines now carry `device` and `prefix` for sentence-transformers embedders. Specs
  written by 0.1.x load with no prefix, so their embeddings are unchanged.

### Added

- `SentenceTransformerEmbedder(prefix=...)`: text prepended to every sample. `None` (default) uses
  `"query: "` for E5 models and nothing otherwise.
- `SeedWarning`: raised as a warning when the labeled seed misses a class or has fewer than 2
  examples for a class. A seed with a single class is now a clear `ValueError`.
- Constants `DEFAULT_MODEL_NAME`, `DEFAULT_COVERAGE_WEIGHT`, `DEFAULT_PROXY`, and a test that keeps
  every default in one place.
- `benchmarks/tuning_massive.py` and `benchmarks/DATASETS.md`: tuning harness and the rule that
  tuning datasets are never used for published results.
- `benchmarks/credible/`: protocol written before the results, 5 public datasets, 20 paired draws,
  10 methods, confidence intervals, the measured cost and quality of embedding options, and an
  abandoned experiment (adaptive coverage weight). `docs/quand-utiliser-valora.md` says when a simpler
  method is enough.
- A 9-line self-contained README quickstart, executed by the test suite.

### Fixed

- `build_embedder` lost the `device` of a `SentenceTransformerEmbedder`, so a pipeline saved for GPU
  came back on the default device.

### Measured, no change

- Deduplication stays off by default: no gain at thresholds 0.95 and 0.98, a loss at 0.90, even with
  50% simulated duplicates (`benchmarks/results_step2/README.md`).

## [0.1.3] - 2026-12-28

### Added

- Embedding-based value estimation (`ValueEstimator`) combining `difficulty`, `representativeness`,
  and `label_noise` signals.
- Selection strategies (`select`): `facility_location`, `value`, and `random`.
- Semantic deduplication (`dedupe`) and composable `ValueSelectionPipeline` with serialization.
- Plug-in embedders: `HashingEmbedder` and optional `SentenceTransformerEmbedder`.
- Reproducible selection benchmarks and research notes.
- Packaging metadata, CI for Python 3.11 to 3.13 on Linux and Windows, and PyPI trusted publishing.

[Unreleased]: https://github.com/dkd82/valora/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/dkd82/valora/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/dkd82/valora/releases/tag/v0.1.3
