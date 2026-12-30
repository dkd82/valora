"""Per-example valuation signals for valora.

This module implements the cheap, model-agnostic signals that estimate how
useful each example is for labelling, keeping or removing. All signals return
one float per row and rely only on embeddings, a cheap proxy classifier and
optional labels:

- :func:`representativeness`: mean cosine similarity to the ``k`` nearest
  neighbours. High value means the example sits in a dense, typical region.
- :func:`difficulty`: proxy uncertainty or proxy error. High value means the
  example is informative, hard or near a decision boundary. It can run in an
  out-of-fold, full-label mode or in a seed-labeled active-learning mode.
- :func:`label_noise`: fraction of nearest neighbours carrying a different
  label. High value suggests a likely mislabeled example.
- :func:`cosine_similarity`: cosine similarity helper used by the selection
  and deduplication building blocks.

The proxy classifiers can be configured with ``proxy="linear"`` (logistic
regression pipeline) or ``proxy="knn"`` (distance-weighted k-NN).
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

__all__ = [
    "representativeness",
    "difficulty",
    "label_noise",
    "cosine_similarity",
    "SeedWarning",
    "MIN_SEED_PER_CLASS",
    "DEFAULT_PROXY",
]

#: Proxy used everywhere unless told otherwise (difficulty, ValueEstimator, pipelines, platform).
DEFAULT_PROXY = "linear"

#: Fewer labeled examples than this for a class makes the proxy unreliable for that class.
MIN_SEED_PER_CLASS = 2


class SeedWarning(UserWarning):
    """The labeled seed is too small or misses a class, so difficulty scores are unreliable."""


def _check_seed(seed_labels: np.ndarray, all_labels: np.ndarray) -> None:
    """Warn about seeds that make the proxy unreliable; fail when it cannot be fitted.

    Arguments:
        seed_labels: Labels of the seed rows.
        all_labels: Labels of every row. In pure active learning these may be placeholders, in
            which case the missing-class check only covers what the caller provided.
    """
    seed_classes, seed_counts = np.unique(seed_labels, return_counts=True)
    if len(seed_classes) < 2:
        raise ValueError(
            "the labeled seed contains a single class: label at least two classes "
            "before scoring (ideally a few examples of each)"
        )
    missing = [c for c in np.unique(all_labels) if c not in set(seed_classes.tolist())]
    if missing:
        shown = ", ".join(repr(m) for m in missing[:5]) + (", ..." if len(missing) > 5 else "")
        warnings.warn(
            f"{len(missing)} class(es) have no example in the seed ({shown}): the proxy cannot "
            "predict them, so examples of those classes will look uniformly uncertain. "
            "Add seed examples for each class.",
            SeedWarning,
            stacklevel=3,
        )
    rare = seed_classes[seed_counts < MIN_SEED_PER_CLASS]
    if len(rare):
        warnings.warn(
            f"{len(rare)} class(es) have fewer than {MIN_SEED_PER_CLASS} seed examples: the "
            "proxy will be unreliable for them. Add a few more seed examples per class.",
            SeedWarning,
            stacklevel=3,
        )


def cosine_similarity(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Cosine similarity between rows of X and rows of Y (or X itself).

    Arguments:
        X: Array shaped ``(n, d)``.
        Y: Optional array shaped ``(m, d)``. When omitted, ``X`` is compared
            with itself.

    Returns:
        A float32 matrix shaped ``(n, m)`` where entry ``(i, j)`` is the cosine
        similarity between ``X[i]`` and ``Y[j]``. Zero rows yield zeros.
    """
    X = np.asarray(X, dtype=np.float32)
    Y = X if Y is None else np.asarray(Y, dtype=np.float32)
    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    Yn = Y / np.clip(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12, None)
    return Xn @ Yn.T


def _n_neighbors(n: int, k: int) -> int:
    return int(max(1, min(k, n - 1))) if n > 1 else 1


def representativeness(X: np.ndarray, k: int = 10) -> np.ndarray:
    """Mean cosine similarity to the k nearest neighbors.

    High value = the sample sits in a dense region (typical of the data
    distribution). Low value = the sample is isolated / novel.

    Arguments:
        X: Embedding matrix shaped ``(n, d)``. Rows are expected to be L2
            normalized for cosine-based neighbors, though the metric handles
            arbitrary non-zero rows.
        k: Number of neighbors to average. It is clipped to ``n - 1``.

    Returns:
        Array shaped ``(n,)`` with values in ``[-1, 1]``. A single-row input
        returns ``[1.0]``.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    kk = _n_neighbors(n, k)
    nn = NearestNeighbors(n_neighbors=kk + 1, metric="cosine").fit(X)
    dist, _ = nn.kneighbors(X)
    return (1.0 - dist[:, 1:]).mean(axis=1)


def label_noise(X: np.ndarray, labels: np.ndarray, k: int = 10) -> np.ndarray:
    """Fraction of the k nearest neighbors carrying a different label.

    High value = the example looks mislabeled (its neighborhood disagrees).

    Arguments:
        X: Embedding matrix shaped ``(n, d)``.
        labels: Label array aligned with the rows of ``X``.
        k: Number of neighbors to inspect. Clipped to ``n - 1``.

    Returns:
        Array shaped ``(n,)`` in ``[0, 1]``. A single-row input returns ``[0.0]``.
    """
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = X.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    kk = _n_neighbors(n, k)
    nn = NearestNeighbors(n_neighbors=kk + 1, metric="cosine").fit(X)
    idx = nn.kneighbors(X, return_distance=False)[:, 1:]
    neighbor_labels = labels[idx]
    agree = (neighbor_labels == labels[:, None]).mean(axis=1)
    return 1.0 - agree


def _make_proxy(kind: str, X: np.ndarray, y: np.ndarray, k: int):
    """Build a cheap proxy classifier. No target model is trained here."""
    if kind == "knn":
        return KNeighborsClassifier(
            n_neighbors=int(max(1, min(k, len(y)))), weights="distance", metric="cosine"
        ).fit(X, y)
    if kind == "linear":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=0)
        )
        return model.fit(X, y)
    raise ValueError(f"unknown proxy: {kind!r}")


def _proxy_true_proba(
    proxy,
    X: np.ndarray,
    labels: np.ndarray,
    eval_idx: np.ndarray,
) -> np.ndarray:
    proba = proxy.predict_proba(X[eval_idx])
    col_of = {c: i for i, c in enumerate(proxy.classes_)}
    out = np.zeros(len(eval_idx), dtype=np.float64)
    for row, lab in enumerate(labels[eval_idx]):
        col = col_of.get(lab, -1)
        if col >= 0:
            out[row] = proba[row, col]
    return out


def difficulty(
    X: np.ndarray,
    labels: np.ndarray | None = None,
    seed_idx: np.ndarray | None = None,
    k: int = 10,
    n_folds: int = 5,
    label_mask: np.ndarray | None = None,
    proxy: str = DEFAULT_PROXY,
) -> np.ndarray:
    """Proxy difficulty of each example, computed without training the target model.

    Two modes are supported:

    - **Active learning (``seed_idx`` given)**: a proxy classifier
      (``"knn"`` or ``"linear"``) is fit on the seed labels. Every example gets
      its predictive uncertainty (``1 - max class probability``), and rows
      selected by ``label_mask`` (default: all rows) get the proxy error on
      their own label.
    - **Curation (no ``seed_idx``)**: an out-of-fold proxy on the full labels
      yields ``1 - p(true label)``.

    High value = the model is unsure or gets it wrong, i.e. the example is
    informative.

    Arguments:
        X: Embedding matrix shaped ``(n, d)``.
        labels: Label array aligned with ``X``. Required when ``seed_idx`` is
            provided or when using the out-of-fold mode.
        seed_idx: Indices of labeled seed examples for active learning.
        k: Neighbor count used by the k-NN proxy.
        n_folds: Maximum number of cross-validation folds in curation mode.
            It is reduced when the smallest class has fewer examples.
        label_mask: Optional boolean mask selecting rows that receive their
            proxy error in seed mode.
        proxy: Proxy classifier family, ``"linear"`` (default) or ``"knn"``.

    Returns:
        Array shaped ``(n,)`` with values in ``[0, 1]``.

    Raises:
        ValueError: If neither labels nor ``seed_idx`` is provided, if
            ``seed_idx`` is given without labels, or if ``proxy`` is unknown.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if labels is not None:
        labels = np.asarray(labels)

    if labels is None and seed_idx is None:
        raise ValueError("difficulty requires either labels or seed_idx")

    if seed_idx is not None:
        if labels is None:
            raise ValueError("seed_idx requires labels")
        train_idx = np.asarray(seed_idx)
        _check_seed(labels[train_idx], labels)
        clf = _make_proxy(proxy, X[train_idx], labels[train_idx], k)
        proba = clf.predict_proba(X)
        col_of = {c: i for i, c in enumerate(clf.classes_)}
        score = 1.0 - proba.max(axis=1)
        mask = np.ones(n, dtype=bool) if label_mask is None else np.asarray(label_mask, dtype=bool)
        for i in np.flatnonzero(mask):
            col = col_of.get(labels[i], -1)
            if col >= 0:
                score[i] = 1.0 - proba[i, col]
        return score

    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        return np.zeros(n, dtype=np.float64)
    folds = int(max(2, min(n_folds, counts.min())))
    score = np.zeros(n, dtype=np.float64)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    for train_idx, eval_idx in skf.split(X, labels):
        clf = _make_proxy(proxy, X[train_idx], labels[train_idx], k)
        score[eval_idx] = 1.0 - _proxy_true_proba(clf, X, labels, eval_idx)
    return score
