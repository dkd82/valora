"""Semantic deduplication for valora.

:func:`dedupe` removes near-duplicate examples from an embedding pool before
selection. Two examples with cosine similarity greater than or equal to
``threshold`` are considered duplicates. When value scores are provided, the
highest-value example of each duplicate group is kept, so deduplication is
value-aware instead of arbitrary.

Example:
    >>> X = HashingEmbedder().embed_normed(["cat sat", "cat sat", "dog ran"])
    >>> keep = dedupe(X, threshold=0.99, scores=scores)
    >>> len(keep)
    2
"""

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

    Arguments:
        X: Embedding matrix shaped ``(n, d)``. Rows are L2-normalized before
            computing cosine similarity.
        threshold: Similarity threshold in ``(0, 1]``. Higher values keep more
            examples (only near-identical rows are dropped).
        scores: Optional value scores aligned with ``X``. Higher scores are
            processed first and retained over their duplicates.

    Returns:
        Integer array of kept row indices. An empty input returns an empty
        integer array.

    Raises:
        ValueError: If ``threshold`` is outside ``(0, 1]`` or if ``scores``
        does not have the same length as ``X``.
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
