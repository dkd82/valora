"""Budget-constrained example selection for valora.

Given a per-example value score and an embedding matrix, :func:`select`
chooses a batch of examples to label. Three strategies are available:

- ``"facility_location"`` (default): greedy maximization of a monotone
  submodular objective that trades off example value against facility-location
  coverage of the embedding space. The batch is informative and diverse instead
  of a pile of near-duplicates.
- ``"value"``: greedy top-``budget`` by value score, without diversity.
- ``"random"``: uniform random baseline for paired experiments.

The greedy loop never materializes the full ``n x n`` similarity matrix when
it would exceed the memory budget: it streams rows in chunks, keeping memory
bounded on medium-scale pools. Candidate restrictions (for example the output
of :func:`valora.dedupe`) and already selected examples are supported.

Example:
    >>> chosen = select(scores, X, budget=0.05, strategy="facility_location")
    >>> len(chosen)
    ...
"""

from __future__ import annotations

import numpy as np

from .signals import cosine_similarity

__all__ = [
    "select",
    "select_uncertainty_diversity",
    "DEFAULT_MEMORY_ELEMS",
    "DEFAULT_COVERAGE_WEIGHT",
]

DEFAULT_MEMORY_ELEMS = 50_000_000  # ~200 MB in float32
DEFAULT_COVERAGE_WEIGHT = 2.0


def resolve_budget(budget: int | float, n: int) -> int:
    """Turn a fraction (0, 1] or an absolute count into a number of examples.

    Arguments:
        budget: Fraction of ``n`` when passed as a float in ``[0, 1]``, or an
            absolute non-negative integer count.
        n: Number of available rows.

    Returns:
        Number of examples to select, rounded for fractions and capped at ``n``
        for absolute counts.

    Raises:
        ValueError: If a fractional budget is outside ``[0, 1]`` or an integer
            budget is negative.
    """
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
    coverage_weight: float = DEFAULT_COVERAGE_WEIGHT,
    candidates: np.ndarray | None = None,
    already_selected: np.ndarray | None = None,
    memory_elems: int = DEFAULT_MEMORY_ELEMS,
    random_state: int = 0,
) -> list[int]:
    """Choose ``budget`` examples to label, from value scores and embeddings.

    Strategies:
        ``"facility_location"`` (default):
            Greedy maximization of a monotone submodular objective that trades
            off example value against coverage of the embedding space, so a
            batch is both informative and diverse instead of a cluster of
            near-duplicates.
        ``"value"``:
            Greedy top-``budget`` by value score (no diversity).
        ``"random"``:
            Uniform random baseline.

    The greedy loop never materializes the full ``n x n`` similarity matrix; it
    streams rows in chunks, so memory stays bounded on medium-scale pools.

    Arguments:
        scores: Per-example value scores aligned with ``X``.
        X: Embedding matrix shaped ``(n, d)``. Rows are L2-normalized
            internally before computing cosine coverage.
        budget: Fraction in ``[0, 1]`` or absolute count, resolved with
            :func:`resolve_budget`.
        strategy: One of ``"facility_location"``, ``"value"`` or ``"random"``.
        value_weight: Weight of the value term in the facility-location
            objective. Set to ``0`` for coverage-only selection.
        coverage_weight: Weight of the facility-location coverage term. The default (2.0) is
            the value used by the pipeline, the platform and the published benchmarks; on tuning
            data, coverage-heavy settings beat value-heavy ones.
        candidates: Optional indices restricting which rows may be selected.
        already_selected: Optional indices considered already covered, so new
            picks add coverage relative to them.
        memory_elems: Maximum number of elements for the dense similarity
            matrix. Above this threshold rows are streamed in chunks.
        random_state: Seed used by the ``"random"`` strategy.

    Returns:
        List of selected row indices.

    Raises:
        ValueError: If ``scores`` and ``X`` length differ, if no candidates are
            available, or if ``strategy`` is unknown.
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
    """Convenience wrapper (use only on small inputs).

    Arguments:
        X: Embedding matrix shaped ``(n, d)``.

    Returns:
        Dense ``(n, n)`` cosine similarity matrix.
    """
    return cosine_similarity(X, X)


def select_uncertainty_diversity(
    proba: np.ndarray,
    X: np.ndarray,
    budget: int | float,
    pool_factor: int = 5,
    candidates: np.ndarray | None = None,
    already_selected: np.ndarray | None = None,
    memory_elems: int = DEFAULT_MEMORY_ELEMS,
    random_state: int = 0,
) -> list[int]:
    """Uncertainty first, then diversity: the ``mix_unc_div`` strategy of the credible benchmark.

    Keep the ``pool_factor * budget`` candidates on which *your* model is the most uncertain
    (entropy of its predicted class probabilities), then pick ``budget`` of them that cover the
    embedding space best (facility location, coverage only), relative to the examples already
    selected. Unlike :func:`select`, the uncertainty comes from the model you are training, so
    it needs a model already fitted on a few labels; it is not a proxy score.

    This is an explicit, opt-in strategy: nothing else in valora calls it, and the defaults of
    :func:`select`, :class:`~valora.ValueEstimator` and the pipeline are unchanged. Measured
    results are in ``benchmarks/credible/RESULTS.md`` (strategy ``mix_unc_div``); read the
    limits there before relying on it.

    Arguments:
        proba: Predicted class probabilities shaped ``(n, n_classes)``, aligned with the rows of
            ``X`` (for example ``model.predict_proba`` on the whole pool). Only the rows of the
            candidates are used.
        X: Embedding matrix shaped ``(n, d)`` used for the diversity step.
        budget: Fraction in ``[0, 1]`` or absolute count (see :func:`resolve_budget`), of the
            number of candidates.
        pool_factor: Size of the uncertain shortlist, as a multiple of the batch size
            (default 5, the value measured in the benchmark).
        candidates: Optional indices allowed to be selected. Defaults to every row that is not in
            ``already_selected``.
        already_selected: Indices already labeled (or chosen): never selected again, and counted
            as covered in the diversity step.
        memory_elems: Memory budget of the diversity step, as in :func:`select`.
        random_state: Passed to :func:`select`.

    Returns:
        List of selected row indices.

    Raises:
        ValueError: If shapes disagree, ``pool_factor`` is below 1, or no candidate is left.
    """
    proba = np.asarray(proba, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if proba.ndim != 2 or proba.shape[0] != n:
        raise ValueError("proba must be shaped (n, n_classes), aligned with X")
    if pool_factor < 1:
        raise ValueError("pool_factor must be at least 1")
    done = np.zeros(n, dtype=bool)
    if already_selected is not None:
        done[np.asarray(already_selected, dtype=int)] = True
    if candidates is None:
        allowed = ~done
    else:
        allowed = np.zeros(n, dtype=bool)
        allowed[np.asarray(candidates, dtype=int)] = True
        allowed &= ~done
    pool = np.flatnonzero(allowed)
    if len(pool) == 0:
        raise ValueError("no candidate examples to select from")
    b = resolve_budget(budget, len(pool))
    if b == 0:
        return []
    p = np.clip(proba[pool], 1e-12, 1.0)
    entropy = -(p * np.log(p)).sum(axis=1)
    shortlist = pool[np.argsort(-entropy, kind="stable")[: pool_factor * b]]
    return select(
        np.zeros(n),
        X,
        b,
        strategy="facility_location",
        value_weight=0.0,
        coverage_weight=1.0,
        candidates=shortlist,
        already_selected=already_selected,
        memory_elems=memory_elems,
        random_state=random_state,
    )
