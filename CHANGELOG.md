# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.2] - 2026-12-28

### Changed

- Remove third-party project mention from the README.

## [0.1.1] - 2026-12-28

### Changed

- Adopt PEP 639 license metadata (`license` SPDX and `license-files`).
- Add Python 3.13 to the CI matrix and package classifiers.
- Update GitHub Actions to Node 24 compatible versions.
- Add README badges, Dependabot configuration, and repository automation.

### Fixed

- `ValueSelectionPipeline.from_dict` now defaults `coverage_weight` to `2.0`, matching the dataclass default.
- Use a portable temporary directory in the optional HF benchmark (Windows support).

## [0.1.0] - 2026-12-28

### Added

- Initial open-source release.
- Embedding-based value estimation (`ValueEstimator`) combining `difficulty`, `representativeness`,
  and `label_noise` signals.
- Selection strategies (`select`): `facility_location`, `value`, and `random`.
- Semantic deduplication (`dedupe`) and composable `ValueSelectionPipeline` with serialization.
- Plug-in embedders: `HashingEmbedder` and optional `SentenceTransformerEmbedder`.
- Reproducible selection benchmarks and research notes.

[Unreleased]: https://github.com/dkd82/valora/compare/v0.1.2...HEAD
[0.1.2]: https://pypi.org/project/valora-dc/0.1.2/
[0.1.1]: https://github.com/dkd82/valora/releases/tag/v0.1.1
[0.1.0]: https://github.com/dkd82/valora/releases/tag/v0.1.0
