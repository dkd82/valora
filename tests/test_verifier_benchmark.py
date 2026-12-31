"""Unit tests of the building blocks of benchmarks/verifier (no data download, no GPU)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "verifier"))

import verifier_lib as vl  # noqa: E402


def _toy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.array(["a", "b", "c", "d"] * (n // 4))
    texts = [f"{c} mot{c} {c}{rng.integers(5)}" for c in labels]
    return texts, labels


def test_neighbors_exclude_self_and_are_deterministic():
    texts, labels = _toy()
    nb = vl.neighbor_classes(texts, labels)
    assert set(nb) == {"a", "b", "c", "d"}
    assert all(c not in v and len(v) == 3 for c, v in nb.items())
    assert nb == vl.neighbor_classes(texts, labels)


@pytest.mark.parametrize("mode", vl.MODES)
@pytest.mark.parametrize("rate", vl.RATES)
def test_corrupt_changes_exactly_the_flagged_labels(mode, rate):
    texts, labels = _toy()
    nb = vl.neighbor_classes(texts, labels)
    seed = vl.draw_seed("publication", 3, mode, rate)
    noisy, err = vl.corrupt(labels, mode, rate, seed, nb)
    assert err.sum() == max(1, round(rate * len(labels)))
    assert (noisy != labels).sum() == err.sum() and ((noisy != labels) == err).all()
    if mode == "neighbor":
        assert all(n in nb[o] for n, o in zip(noisy[err], labels[err]))
    noisy2, err2 = vl.corrupt(labels, mode, rate, seed, nb)  # paired design: same draw, same noise
    assert (noisy == noisy2).all() and (err == err2).all()


def test_seeds_differ_between_splits_and_draws():
    a = vl.draw_seed("tuning", 0, "uniform", 0.05).generate_state(2)
    b = vl.draw_seed("publication", 0, "uniform", 0.05).generate_state(2)
    c = vl.draw_seed("publication", 1, "uniform", 0.05).generate_state(2)
    assert not (a == b).all() and not (b == c).all()


def test_recall_and_precision():
    is_err = np.zeros(100, dtype=bool)
    is_err[[3, 4, 50]] = True
    perfect = vl.ranking(is_err.astype(float), np.arange(100))
    assert vl.recall_at(perfect, is_err, 0.05) == 1.0
    assert vl.precision_at(perfect, is_err, k=3) == 1.0
    worst = vl.ranking(-is_err.astype(float), np.arange(100))
    assert vl.recall_at(worst, is_err, 0.05) == 0.0


def test_ranking_ties_use_the_tiebreak():
    order = vl.ranking(np.zeros(5), np.array([4, 2, 0, 1, 3]))
    assert list(order) == [2, 3, 1, 4, 0]


def test_methods_find_planted_errors_on_separable_data():
    pytest.importorskip("cleanlab")  # benchmark-only dependency, not installed by CI
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 16)) * 4
    y = np.repeat(np.arange(3), 80)
    X = centers[y] + rng.normal(size=(240, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    noisy, err = vl.corrupt(y, "uniform", 0.05, np.random.SeedSequence(1))
    order_tb = np.random.default_rng(0).permutation(240)
    scores = vl.valora_scores(X, noisy, with_variants=True)
    expected = {"label_noise", "difficulty", "valora_full", "blend_w50", "label_noise_k5"}
    assert expected <= set(scores)
    P, classes = vl.lr_pred_probs(X, noisy)
    scores["cleanlab"] = vl.cleanlab_scores(P, classes, noisy)
    for name in ("label_noise", "difficulty", "cleanlab"):
        assert vl.recall_at(vl.ranking(scores[name], order_tb), err, 0.10) >= 0.8, name


def test_valora_full_equals_the_library_score():
    from valora import ValueEstimator

    rng = np.random.default_rng(2)
    X = rng.normal(size=(90, 8))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = np.array(["x", "y", "z"] * 30)
    ours = vl.valora_scores(X, y)["valora_full"]
    assert np.allclose(ours, ValueEstimator().score(X, labels=y))
