"""Building blocks of the "Vérifier" study (protocol: PROTOCOL.md).

Simulated label errors, review metrics and the compared methods. Every method receives only the
embeddings (or texts) and the *noisy* labels: never the original labels or the error mask.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from valora import ValueEstimator  # noqa: E402
from valora.signals import label_noise  # noqa: E402

RATES = (0.02, 0.05, 0.10)
MODES = ("uniform", "neighbor")
BASE_SEED = {"tuning": 5000, "publication": 7000}
N_NEIGHBOR_CLASSES = 3


# ----------------------------------------------------------------------------- simulated errors
def neighbor_classes(texts, labels, n_neighbors: int = N_NEIGHBOR_CLASSES) -> dict:
    """Closest classes of each class, by cosine of TF-IDF class centroids.

    TF-IDF is the embedding of none of the compared methods (protocol, section 5).
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")
    T = vec.fit_transform(list(texts))
    cent = np.vstack([np.asarray(T[labels == c].mean(axis=0)).ravel() for c in classes])
    cent /= np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-12)
    sim = cent @ cent.T
    np.fill_diagonal(sim, -np.inf)
    k = min(n_neighbors, len(classes) - 1)
    return {c: list(classes[np.argsort(-sim[i], kind="stable")[:k]]) for i, c in enumerate(classes)}


def draw_seed(split: str, draw: int, mode: str, rate: float) -> np.random.SeedSequence:
    code = int(round(rate * 100))
    return np.random.SeedSequence([BASE_SEED[split], draw, MODES.index(mode), code])


def corrupt(labels, mode: str, rate: float, seed, neighbors: dict | None = None):
    """Return (noisy_labels, is_error). Exactly ``max(1, round(rate*n))`` labels are changed."""
    labels = np.asarray(labels)
    n = len(labels)
    rng = np.random.default_rng(seed)
    n_err = max(1, int(round(rate * n)))
    idx = rng.choice(n, size=n_err, replace=False)
    classes = np.unique(labels)
    noisy = labels.copy()
    for i in idx:
        if mode == "uniform":
            pool = [c for c in classes if c != labels[i]]
        elif mode == "neighbor":
            if neighbors is None:
                raise ValueError("neighbor mode needs the neighbor map")
            pool = neighbors[labels[i]]
        else:
            raise ValueError(mode)
        noisy[i] = pool[int(rng.integers(len(pool)))]
    is_error = np.zeros(n, dtype=bool)
    is_error[idx] = True
    return noisy, is_error


# ----------------------------------------------------------------------------- metrics
def ranking(score: np.ndarray, tiebreak: np.ndarray) -> np.ndarray:
    """Indices from most to least suspect. Ties broken by the draw's fixed permutation."""
    return np.lexsort((tiebreak, -np.asarray(score, dtype=np.float64)))


def recall_at(order: np.ndarray, is_error: np.ndarray, frac: float) -> float:
    n = len(order)
    budget = int(math.ceil(frac * n))
    return float(is_error[order[:budget]].sum() / is_error.sum())


def precision_at(order: np.ndarray, is_error: np.ndarray, k: int = 100) -> float:
    k = min(k, len(order))
    return float(is_error[order[:k]].mean())


# ----------------------------------------------------------------------------- methods
def lr_pred_probs(X: np.ndarray, labels: np.ndarray, n_folds: int = 5):
    """Out-of-fold probabilities of a plain logistic regression (also the input of Cleanlab)."""
    classes, counts = np.unique(labels, return_counts=True)
    folds = int(max(2, min(n_folds, counts.min())))
    P = np.zeros((len(labels), len(classes)))
    col = {c: j for j, c in enumerate(classes)}
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    for tr, ev in skf.split(X, labels):
        clf = LogisticRegression(max_iter=1000).fit(X[tr], labels[tr])
        proba = clf.predict_proba(X[ev])
        for j, c in enumerate(clf.classes_):
            P[np.ix_(ev, [col[c]])] = proba[:, [j]]
    return P, classes


def _rank01(v):
    v = np.asarray(v, dtype=np.float64)
    return (rankdata(v) - 1.0) / max(len(v) - 1.0, 1.0)


def blend_scores(diff: np.ndarray, noise: np.ndarray, w: float) -> np.ndarray:
    return w * _rank01(diff) + (1.0 - w) * _rank01(noise)


def valora_scores(X: np.ndarray, labels: np.ndarray, with_variants: bool = False) -> dict:
    """The Valora candidates of the protocol (sections 4 and 7).

    The signals are computed once and recombined with exactly what ``ValueEstimator.score`` does
    (checked against it in the tests), instead of recomputing them for ``valora_full``.
    """
    est = ValueEstimator()
    raw = est.compute_signals(X, labels=labels)
    total = sum(est.weights.get(k, 0.0) for k in raw)
    full = np.zeros(len(X))
    for name, sig in raw.items():
        full += est.weights.get(name, 0.0) / total * est._normalize(sig)
    out = {"label_noise": raw["label_noise"], "difficulty": raw["difficulty"], "valora_full": full}
    if with_variants:
        for k in (5, 20):
            out[f"label_noise_k{k}"] = label_noise(X, labels, k=k)
        for w in (0.25, 0.5, 0.75):
            out[f"blend_w{int(w * 100)}"] = blend_scores(out["difficulty"], out["label_noise"], w)
    return out


def cleanlab_scores(P: np.ndarray, classes: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Flagged issues first, then the rest; each group by increasing normalized margin."""
    from cleanlab.filter import find_label_issues
    from cleanlab.rank import get_label_quality_scores

    y = np.searchsorted(classes, labels)
    quality = get_label_quality_scores(y, P, method="normalized_margin")
    flagged = find_label_issues(y, P, filter_by="prune_by_noise_rate")
    # Higher = more suspect. Flagged examples get +1 so that they always rank first.
    return (1.0 - quality) + flagged.astype(np.float64)


def llm_scores_for(probs: np.ndarray, classes_llm: list, labels: np.ndarray) -> np.ndarray:
    """1 - P(label) from the LLM's class distribution (one row per text, computed once)."""
    col = {c: j for j, c in enumerate(classes_llm)}
    j = np.array([col[lab] for lab in labels])
    return 1.0 - probs[np.arange(len(labels)), j]
