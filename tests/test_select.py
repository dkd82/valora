from __future__ import annotations

import numpy as np
import pytest

from valora import select
from valora.select import resolve_budget


def test_resolve_budget_fraction_and_count():
    assert resolve_budget(0.5, 10) == 5
    assert resolve_budget(3, 10) == 3
    assert resolve_budget(99, 10) == 10
    assert resolve_budget(0.0, 10) == 0
    with pytest.raises(ValueError):
        resolve_budget(1.5, 10)


def test_value_strategy_picks_top_k():
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    X = np.eye(4)
    assert sorted(select(scores, X, 2, strategy="value")) == [1, 3]


def test_facility_location_is_diverse_and_distinct():
    a = np.tile(np.array([1.0, 0.0]), (10, 1))
    b = np.tile(np.array([0.0, 1.0]), (10, 1))
    X = np.vstack([a, b])
    scores = np.zeros(20)
    sel = select(scores, X, 2, strategy="facility_location", value_weight=0.0)
    assert len(sel) == 2
    assert len(set(sel)) == 2
    clusters = {0 if i < 10 else 1 for i in sel}
    assert clusters == {0, 1}


def test_candidates_restrict_selection():
    X = np.eye(5)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    sel = select(scores, X, 3, strategy="value", candidates=np.array([3, 4]))
    assert set(sel) <= {3, 4}


def test_random_strategy_is_reproducible():
    X = np.eye(10)
    scores = np.zeros(10)
    a = select(scores, X, 3, strategy="random", random_state=7)
    b = select(scores, X, 3, strategy="random", random_state=7)
    assert a == b


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        select(np.zeros(3), np.eye(3), 1, strategy="nope")


def test_zero_budget_returns_empty():
    assert select(np.zeros(3), np.eye(3), 0) == []
