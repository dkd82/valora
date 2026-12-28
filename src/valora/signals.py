from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

__all__ = ["representativeness", "difficulty", "label_noise", "cosine_similarity"]


def cosine_similarity(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Cosine similarity between rows of X and rows of Y (or X itself)."""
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
    proxy: str = "knn",
) -> np.ndarray:
    """Proxy difficulty of each example, computed without training the target model.

    - If ``seed_idx`` is given, a proxy classifier (``"knn"`` or ``"linear"``) is
      fit on the seed labels; every example gets a predictive-uncertainty
      difficulty, and rows selected by ``label_mask`` (default: all rows) get the
      proxy error on their own label. This supports the active-learning setting
      where only the seed is labeled.
    - Otherwise, an out-of-fold proxy on the labels yields ``1 - p(true label)``.

    High value = the model is unsure / gets it wrong, i.e. the example is
    informative.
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
