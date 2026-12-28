from __future__ import annotations

import numpy as np

__all__ = ["dedupe"]


def dedupe(
    X: np.ndarray,
    threshold: float = 0.95,
    scores: np.ndarray | None = None,
) -> np.ndarray:
    """Keep a semantically diverse subset, dropping near-duplicates.

    Two examples with cosine similarity ``>= threshold`` are considered
    duplicates. When ``scores`` are given, the highest-value example of each
    duplicate group wins (so the retained set is not arbitrary).
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if n == 0:
        return np.empty(0, dtype=int)
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")

    X32 = (X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)
    if scores is not None:
        if len(scores) != n:
            raise ValueError("scores and X must have the same length")
        order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    else:
        order = np.arange(n)

    kept: list[int] = []
    for idx in order:
        i = int(idx)
        if not kept:
            kept.append(i)
            continue
        sims = X32[i] @ X32[np.asarray(kept, dtype=int)].T
        if float(sims.max()) < threshold:
            kept.append(i)
    return np.asarray(kept, dtype=int)
