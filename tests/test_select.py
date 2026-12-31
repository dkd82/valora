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


# --- select_uncertainty_diversity ------------------------------------------------------------
def _unc_div_setup(n=200, d=8, c=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    logits = rng.normal(size=(n, c)) * 2
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return X, proba


def test_unc_div_matches_the_benchmark_recipe():
    """Same recipe as benchmarks/credible/run_benchmark.py (mix_unc_div), written out by hand."""
    from valora import select_uncertainty_diversity

    X, proba = _unc_div_setup()
    labeled = np.arange(0, 20)
    unlabeled = np.arange(20, 200)
    p = np.clip(proba[unlabeled], 1e-12, 1.0)
    ent = -(p * np.log(p)).sum(axis=1)
    top = unlabeled[np.argsort(-ent, kind="stable")[: 5 * 10]]
    expected = select(np.zeros(len(X)), X, 10, strategy="facility_location", value_weight=0.0,
                      coverage_weight=1.0, candidates=top, already_selected=labeled,
                      random_state=3)
    got = select_uncertainty_diversity(proba, X, 10, already_selected=labeled, random_state=3)
    assert got == expected


def test_unc_div_picks_from_the_uncertain_shortlist_and_skips_labeled():
    from valora import select_uncertainty_diversity

    X, proba = _unc_div_setup(seed=1)
    labeled = np.arange(0, 30)
    got = select_uncertainty_diversity(proba, X, 8, pool_factor=3, already_selected=labeled)
    assert len(got) == len(set(got)) == 8
    assert not set(got) & set(labeled.tolist())
    p = np.clip(proba, 1e-12, 1.0)
    ent = -(p * np.log(p)).sum(axis=1)
    ent[labeled] = -np.inf
    assert set(got) <= set(np.argsort(-ent)[:24].tolist())


def test_unc_div_respects_candidates_and_fractional_budget():
    from valora import select_uncertainty_diversity

    X, proba = _unc_div_setup(seed=2)
    cands = np.arange(50, 150)
    got = select_uncertainty_diversity(proba, X, 0.1, candidates=cands)
    assert len(got) == 10 and set(got) <= set(cands.tolist())


def test_unc_div_validates_inputs_and_leaves_defaults_alone():
    from valora import select_uncertainty_diversity
    from valora.select import DEFAULT_COVERAGE_WEIGHT

    X, proba = _unc_div_setup(n=30)
    with pytest.raises(ValueError):
        select_uncertainty_diversity(proba[:-1], X, 5)
    with pytest.raises(ValueError):
        select_uncertainty_diversity(proba, X, 5, pool_factor=0)
    with pytest.raises(ValueError):
        select_uncertainty_diversity(proba, X, 5, already_selected=np.arange(30))
    assert select_uncertainty_diversity(proba, X, 0) == []
    assert DEFAULT_COVERAGE_WEIGHT == 2.0
