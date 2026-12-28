from __future__ import annotations

import numpy as np

from valora import ValueEstimator


def _blobs(n_per=30, dim=8, n_clusters=3, spread=0.05, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim))
    X, y = [], []
    for c in range(n_clusters):
        X.append(centers[c] + spread * rng.normal(size=(n_per, dim)))
        y.extend([c] * n_per)
    return np.vstack(X), np.array(y)


def test_score_in_unit_interval_with_labels():
    X, y = _blobs()
    est = ValueEstimator(k=5)
    s = est.score(X, labels=y)
    assert s.shape == (len(y),)
    assert s.min() >= 0.0 and s.max() <= 1.0


def test_score_without_labels_renormalizes_available_signals():
    X, _ = _blobs()
    est = ValueEstimator(k=5)
    s = est.score(X)
    assert s.shape == (len(X),)
    assert set(est._last_signals) == {"representativeness"}


def test_score_with_seed_produces_difficulty_signal():
    X, y = _blobs()
    seed_idx = np.arange(0, len(y), 5)
    est = ValueEstimator(k=5)
    est.score(X, labels=y, seed_idx=seed_idx)
    assert "difficulty" in est._last_signals


def test_rank_and_minmax_normalization_preserve_order():
    v = np.array([0.1, 0.5, 0.2, 0.9, 0.4])
    rank = ValueEstimator(normalize="rank")._normalize(v)
    mm = ValueEstimator(normalize="minmax")._normalize(v)
    assert np.array_equal(np.argsort(rank), np.argsort(mm))
    assert rank.min() == 0.0 and rank.max() == 1.0
    assert mm.min() == 0.0 and mm.max() == 1.0


def test_invalid_normalize_rejected():
    import pytest

    with pytest.raises(ValueError):
        ValueEstimator(normalize="zscore")


def test_seed_only_coverage_skips_label_noise():
    X, y = _blobs()
    seed_idx = np.arange(0, len(y), 5)
    est = ValueEstimator(k=5)
    est.score(X, labels=y, seed_idx=seed_idx, label_coverage="seed_only")
    assert set(est._last_signals) == {"representativeness", "difficulty"}


def test_invalid_label_coverage_rejected():
    import pytest

    X, y = _blobs()
    with pytest.raises(ValueError):
        ValueEstimator(k=5).score(X, labels=y, label_coverage="partial")
