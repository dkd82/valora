from __future__ import annotations

import numpy as np

from .signals import cosine_similarity

__all__ = ["select", "DEFAULT_MEMORY_ELEMS"]

DEFAULT_MEMORY_ELEMS = 50_000_000  # ~200 MB in float32


def resolve_budget(budget: int | float, n: int) -> int:
    """Turn a fraction (0, 1] or an absolute count into a number of examples."""
    if isinstance(budget, float) and not isinstance(budget, bool):
        if not 0.0 <= budget <= 1.0:
            raise ValueError("fractional budget must be in [0, 1]")
        return int(round(budget * n))
    b = int(budget)
    if b < 0:
        raise ValueError("budget must be non-negative")
    return min(b, n)


def _as_unit_interval(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def select(
    scores: np.ndarray,
    X: np.ndarray,
    budget: int | float,
    strategy: str = "facility_location",
    value_weight: float = 1.0,
    coverage_weight: float = 1.0,
    candidates: np.ndarray | None = None,
    already_selected: np.ndarray | None = None,
    memory_elems: int = DEFAULT_MEMORY_ELEMS,
    random_state: int = 0,
) -> list[int]:
    """Choose ``budget`` examples to label, from value scores and embeddings.

    Strategies
    ----------
    ``"facility_location"`` (default):
        Greedy maximization of a monotone submodular objective that trades off
        example value against coverage of the embedding space, so a batch is
        both informative and diverse instead of a cluster of near-duplicates.
    ``"value"``: greedy top-``budget`` by value score (no diversity).
    ``"random"``: uniform random baseline.

    The greedy loop never materializes the full ``n x n`` similarity matrix; it
    streams rows in chunks, so memory stays bounded on medium-scale pools.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if len(scores) != n:
        raise ValueError("scores and X must have the same length")
    b = resolve_budget(budget, n)
    if b == 0:
        return []

    if candidates is None:
        allowed = np.ones(n, dtype=bool)
    else:
        allowed = np.zeros(n, dtype=bool)
        allowed[np.asarray(candidates, dtype=int)] = True

    if np.count_nonzero(allowed) == 0:
        raise ValueError("no candidate examples to select from")

    if strategy == "random":
        rng = np.random.default_rng(random_state)
        pool = np.flatnonzero(allowed)
        return rng.choice(pool, size=min(b, len(pool)), replace=False).tolist()

    value_norm = _as_unit_interval(scores)

    if strategy == "value":
        order = np.argsort(-value_norm)
        picked: list[int] = []
        for idx in order:
            if allowed[idx]:
                picked.append(int(idx))
            if len(picked) >= b:
                break
        return picked

    if strategy != "facility_location":
        raise ValueError(f"unknown strategy: {strategy!r}")

    X32 = (X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)

    selected: list[int] = []
    taken = np.zeros(n, dtype=bool)
    dense = n * n <= memory_elems
    sim = X32 @ X32.T if dense else None
    chunk = int(max(1, min(n, memory_elems // max(1, n))))

    cover = np.zeros(n, dtype=np.float32)
    if already_selected is not None and len(already_selected) > 0:
        prev = np.asarray(already_selected, dtype=int)
        cover = (sim[prev] if dense else (X32[prev] @ X32.T)).max(axis=0)
        taken[prev] = True

    for _ in range(b):
        if dense:
            marginal = np.maximum(sim - cover[None, :], 0.0).sum(axis=1)
        else:
            marginal = np.empty(n, dtype=np.float64)
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                block = X32[start:end] @ X32.T
                marginal[start:end] = np.maximum(block - cover[None, :], 0.0).sum(axis=1)

        eligible = allowed & ~taken
        m = marginal[eligible]
        lo, hi = float(m.min()), float(m.max())
        if hi - lo > 1e-12:
            marg_norm = (marginal - lo) / (hi - lo)
        else:
            marg_norm = np.zeros(n, dtype=np.float64)

        gains = coverage_weight * marg_norm + value_weight * value_norm
        gains[~eligible] = -np.inf
        best = int(np.argmax(gains))
        if not np.isfinite(gains[best]):
            break
        selected.append(best)
        taken[best] = True
        cover = np.maximum(cover, sim[best] if dense else X32[best] @ X32.T)

    return selected


def similarity_matrix(X: np.ndarray) -> np.ndarray:
    """Convenience wrapper (use only on small inputs)."""
    return cosine_similarity(X, X)
