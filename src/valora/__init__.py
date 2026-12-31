"""valora: data value for the LLM and agent era.

Embedding-based example valuation and active selection, without retraining the
target model. One primitive, a per-example value score in ``[0, 1]``, composes
into reusable building blocks across the data-centric lifecycle.

Modules:
    embed:
        Embedder interface, dependency-free :class:`HashingEmbedder` and
        optional :class:`SentenceTransformerEmbedder`.
    signals:
        Valuation signals: ``representativeness``, ``difficulty`` and
        ``label_noise``.
    value:
        :class:`ValueEstimator`, which normalizes and combines signals into a
        single value score.
    select:
        Budgeted selection strategies (``facility_location``, ``value``,
        ``random``) with memory-bounded streaming, and the opt-in
        ``select_uncertainty_diversity`` (uncertainty then diversity).
    dedupe:
        Value-aware semantic deduplication by cosine similarity threshold.
    pipeline:
        :class:`ValueSelectionPipeline`, a serializable end-to-end pipeline.

Quickstart:
    >>> from valora import HashingEmbedder, ValueEstimator, ValueSelectionPipeline
    >>> pipeline = ValueSelectionPipeline(
    ...     embedder=HashingEmbedder(dim=256),
    ...     estimator=ValueEstimator(),
    ...     budget=0.05,
    ...     dedupe_threshold=0.98,
    ... )
    >>> result = pipeline.run(texts, labels=labels, seed_idx=seed_idx, label_coverage="seed_only")
    >>> chosen = [texts[i] for i in result.selected]
"""

from __future__ import annotations

from .dedupe import dedupe
from .embed import DEFAULT_MODEL_NAME, Embedder, HashingEmbedder, SentenceTransformerEmbedder
from .pipeline import SelectionResult, ValueSelectionPipeline, build_embedder
from .select import resolve_budget, select, select_uncertainty_diversity
from .signals import SeedWarning, difficulty, label_noise, representativeness
from .value import DEFAULT_WEIGHTS, ValueEstimator

__version__ = "0.2.0"

__all__ = [
    "Embedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "DEFAULT_MODEL_NAME",
    "ValueEstimator",
    "DEFAULT_WEIGHTS",
    "ValueSelectionPipeline",
    "SelectionResult",
    "build_embedder",
    "select",
    "select_uncertainty_diversity",
    "resolve_budget",
    "dedupe",
    "representativeness",
    "difficulty",
    "label_noise",
    "SeedWarning",
    "__version__",
]
