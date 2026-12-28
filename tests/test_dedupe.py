from __future__ import annotations

import numpy as np
import pytest

from valora import dedupe


def test_dedupe_removes_identical_vectors():
    X = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    kept = dedupe(X, threshold=0.95)
    assert len(kept) == 2
    assert 2 in kept


def test_dedupe_keeps_highest_score_representative():
    X = np.array([[1.0, 0.0], [0.5, 0.5], [1.0, 0.0]])
    scores = np.array([0.1, 0.5, 0.9])
    kept = dedupe(X, threshold=0.99, scores=scores)
    assert 2 in kept
    assert 0 not in kept


def test_dedupe_threshold_one_keeps_all_distinct():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 4))
    kept = dedupe(X, threshold=1.0)
    assert len(kept) == 8


def test_dedupe_empty_and_single():
    assert len(dedupe(np.zeros((0, 3)))) == 0
    assert len(dedupe(np.zeros((1, 3)))) == 1


def test_dedupe_invalid_threshold():
    with pytest.raises(ValueError):
        dedupe(np.eye(3), threshold=0.0)
