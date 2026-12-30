from __future__ import annotations

import numpy as np
import pytest

from valora import HashingEmbedder
from valora.signals import (
    cosine_similarity,
    difficulty,
    label_noise,
    representativeness,
)


def _blobs(n_per=30, dim=8, n_clusters=3, spread=0.05, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim))
    X, y = [], []
    for c in range(n_clusters):
        X.append(centers[c] + spread * rng.normal(size=(n_per, dim)))
        y.extend([c] * n_per)
    return np.vstack(X), np.array(y)


def test_cosine_similarity_range_and_self():
    X = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    S = cosine_similarity(X)
    assert S.shape == (3, 3)
    assert np.allclose(np.diag(S), 1.0)
    assert np.allclose(S[0, 2], 0.0)


def test_representativeness_high_in_dense_region():
    rng = np.random.default_rng(0)
    dense = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (20, 1)) + 0.01 * rng.normal(size=(20, 4))
    far = np.array([[0.0, 0.0, 0.0, 1.0]])
    rep = representativeness(np.vstack([dense, far]), k=5)
    assert rep[-1] < rep[:-1].mean()


def test_representativeness_handles_single_sample():
    assert np.allclose(representativeness(np.zeros((1, 4))), 1.0)


def test_label_noise_detects_outliers():
    X, y = _blobs()
    noisy = y.copy()
    noisy[0] = 1 - noisy[0]
    noise = label_noise(X, noisy, k=5)
    assert noise[0] == pytest.approx(1.0)
    assert noise[5] < 0.5


def test_difficulty_out_of_fold_prefers_boundary():
    X, y = _blobs(n_per=40, n_clusters=2, seed=1)
    d = difficulty(X, labels=y, k=5, n_folds=4)
    assert d.shape == (len(y),)
    assert d.min() >= 0.0 and d.max() <= 1.0
    assert d.mean() < 0.5


def test_difficulty_with_seed_uses_uncertainty_for_unlabeled():
    X, y = _blobs(seed=2)
    seed_idx = np.arange(0, len(y), 5)
    d = difficulty(X, labels=y, seed_idx=seed_idx, k=5)
    assert d.shape == (len(y),)
    assert d.min() >= 0.0 and d.max() <= 1.0


def test_difficulty_requires_labels_or_seed():
    with pytest.raises(ValueError):
        difficulty(np.zeros((5, 3)))


def test_hashing_embedder_is_deterministic_and_normalized():
    emb = HashingEmbedder(dim=64)
    texts = ["the cat sat", "the cat sat", "a dog ran"]
    X = emb.embed_normed(texts)
    assert X.shape == (3, 64)
    assert np.allclose(X[0], X[1])
    assert not np.allclose(X[0], X[2])
    assert np.allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-9)


def _toy(n_per_class=20, classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(loc=3 * c, size=(n_per_class, 4)) for c in range(classes)])
    y = np.repeat(np.arange(classes), n_per_class)
    return X, y


def test_seed_missing_a_class_warns():
    import pytest

    from valora import SeedWarning

    X, y = _toy()
    seed = np.r_[np.flatnonzero(y == 0)[:5], np.flatnonzero(y == 1)[:5]]  # class 2 absent
    with pytest.warns(SeedWarning, match="no example in the seed"):
        difficulty(X, labels=y, seed_idx=seed, proxy="linear")


def test_seed_with_a_single_example_for_a_class_warns():
    import pytest

    from valora import SeedWarning

    X, y = _toy()
    seed = np.r_[np.flatnonzero(y == 0)[:5], np.flatnonzero(y == 1)[:5], np.flatnonzero(y == 2)[:1]]
    with pytest.warns(SeedWarning, match="fewer than 2"):
        difficulty(X, labels=y, seed_idx=seed, proxy="linear")


def test_seed_with_one_class_is_a_clear_error():
    import pytest

    X, y = _toy()
    with pytest.raises(ValueError, match="single class"):
        difficulty(X, labels=y, seed_idx=np.flatnonzero(y == 0)[:6])


def test_balanced_seed_does_not_warn():
    import warnings

    X, y = _toy()
    seed = np.concatenate([np.flatnonzero(y == c)[:4] for c in range(3)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        difficulty(X, labels=y, seed_idx=seed, proxy="linear")
