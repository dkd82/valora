# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.3] - 2026-12-28

### Added

- Embedding-based value estimation (`ValueEstimator`) combining `difficulty`, `representativeness`,
  and `label_noise` signals.
- Selection strategies (`select`): `facility_location`, `value`, and `random`.
- Semantic deduplication (`dedupe`) and composable `ValueSelectionPipeline` with serialization.
- Plug-in embedders: `HashingEmbedder` and optional `SentenceTransformerEmbedder`.
- Reproducible selection benchmarks and research notes.
- Packaging metadata, CI for Python 3.11 to 3.13 on Linux and Windows, and PyPI trusted publishing.

[Unreleased]: https://github.com/dkd82/valora/compare/v0.1.3...HEAD
[0.1.3]: https://github.com/dkd82/valora/releases/tag/v0.1.3
