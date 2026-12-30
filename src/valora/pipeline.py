"""Composable end-to-end valuation pipeline for valora.

:class:`ValueSelectionPipeline` chains the building blocks of the library:

1. embed samples with any :class:`valora.embed.Embedder`;
2. estimate a per-example value score with :class:`valora.value.ValueEstimator`;
3. optionally remove near-duplicates with :func:`valora.dedupe.dedupe`;
4. select a budgeted, diverse batch with :func:`valora.select.select`.

Everything upstream of the embedder is data-agnostic and everything downstream
is model-agnostic: the target model is never trained to run the pipeline. The
pipeline configuration can be serialized with :meth:`ValueSelectionPipeline.to_dict`
and rebuilt with :meth:`ValueSelectionPipeline.from_dict`.

Example:
    >>> pipeline = ValueSelectionPipeline(
    ...     embedder=HashingEmbedder(dim=128),
    ...     estimator=ValueEstimator(),
    ...     budget=0.05,
    ...     dedupe_threshold=0.98,
    ... )
    >>> result = pipeline.run(texts, labels=labels, seed_idx=seed_idx, label_coverage="seed_only")
    >>> chosen = [texts[i] for i in result.selected]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .dedupe import dedupe
from .embed import (
    DEFAULT_MODEL_NAME,
    Embedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
)
from .select import DEFAULT_COVERAGE_WEIGHT, resolve_budget, select
from .signals import DEFAULT_PROXY
from .value import ValueEstimator

__all__ = ["ValueSelectionPipeline", "SelectionResult", "build_embedder"]


@dataclass
class SelectionResult:
    """Outcome of a pipeline run.

    Attributes:
        selected: Integer array of selected row indices in selection order.
        scores: Per-example value scores aligned with the input samples.
        signals: Raw signals computed during valuation, keyed by signal name.
        deduped: Candidate indices returned by deduplication when enabled,
            otherwise ``None``.
        strategy: Selection strategy used for the run.
        budget: Resolved number of examples requested for selection.
    """

    selected: np.ndarray
    scores: np.ndarray
    signals: dict[str, np.ndarray] = field(default_factory=dict)
    deduped: np.ndarray | None = None
    strategy: str = "facility_location"
    budget: int = 0

    def __len__(self) -> int:
        return int(len(self.selected))


def _embedder_spec(embedder: Embedder) -> dict[str, Any]:
    spec: dict[str, Any] = {"class": type(embedder).__name__, "dim": int(embedder.dim)}
    for name in ("model_name", "device", "prefix", "ngrams", "seed"):
        if hasattr(embedder, name):
            spec[name] = getattr(embedder, name)
        elif hasattr(embedder, "_" + name):
            spec[name] = getattr(embedder, "_" + name)
    return spec


def build_embedder(spec: dict[str, Any]) -> Embedder:
    """Reconstruct an embedder from its serialized spec.

    Arguments:
        spec: Dictionary with a ``"class"`` key equal to ``"HashingEmbedder"``
            or ``"SentenceTransformerEmbedder"``, plus the constructor
            parameters recorded by :meth:`ValueSelectionPipeline.to_dict`.

    Returns:
        A new :class:`Embedder` instance.

    Raises:
        ValueError: If the embedder class is not supported.
    """
    cls = spec.get("class")
    if cls == "HashingEmbedder":
        return HashingEmbedder(
            dim=int(spec.get("dim", 256)),
            ngrams=int(spec.get("ngrams", 2)),
            seed=int(spec.get("seed", 0)),
        )
    if cls == "SentenceTransformerEmbedder":
        return SentenceTransformerEmbedder(
            spec.get("model_name", DEFAULT_MODEL_NAME),
            device=spec.get("device"),
            # Specs saved before 0.2.0 have no prefix and were embedded without one.
            prefix=spec.get("prefix", ""),
        )
    raise ValueError(f"cannot rebuild embedder of class {cls!r}")


@dataclass
class ValueSelectionPipeline:
    """Composable pipeline: embed -> score value -> (dedupe) -> select.

    Everything upstream of the embedder is data-agnostic and everything
    downstream is model-agnostic: the target model is never trained to run the
    pipeline, which is the "value without retraining" promise.

    Parameters:
        embedder: Any :class:`Embedder` implementation.
        estimator: Value estimator combining signals into a score.
        budget: Fraction in ``[0, 1]`` or absolute number of examples.
        strategy: ``"facility_location"``, ``"value"`` or ``"random"``.
        dedupe_threshold: Optional cosine similarity threshold for dedupe. If
            omitted, all rows are candidates.
        value_weight: Weight of the value term in facility-location selection.
        coverage_weight: Weight of the coverage term in facility-location
            selection.
        random_state: Seed for random strategies and reproducible runs.
    """

    embedder: Embedder
    estimator: ValueEstimator = field(default_factory=ValueEstimator)
    budget: int | float = 0.1
    strategy: str = "facility_location"
    dedupe_threshold: float | None = None
    value_weight: float = 1.0
    coverage_weight: float = DEFAULT_COVERAGE_WEIGHT
    random_state: int = 0

    def run(
        self,
        samples,
        labels: np.ndarray | None = None,
        seed_idx: np.ndarray | None = None,
        label_coverage: str = "full",
    ) -> SelectionResult:
        """Run the full pipeline on raw samples.

        Arguments:
            samples: Iterable of raw samples accepted by the embedder.
            labels: Optional label array aligned with ``samples``.
            seed_idx: Optional indices of labeled seed examples when using
                ``label_coverage="seed_only"``. These rows are already labeled, so they
                are never selected again and count as covered.
            label_coverage: ``"full"`` (labels known for every row) or
                ``"seed_only"`` (only the seed is labeled).

        Returns:
            A :class:`SelectionResult` containing selected indices, scores,
            computed signals, optional deduplicated candidates, strategy and
            resolved budget.
        """
        X = self.embedder.embed_normed(samples)
        scores = self.estimator.score(
            X, labels=labels, seed_idx=seed_idx, label_coverage=label_coverage
        )

        deduped = None
        candidates = None
        already_selected = None
        if self.dedupe_threshold is not None:
            deduped = dedupe(X, threshold=self.dedupe_threshold, scores=scores)
            candidates = deduped
        if seed_idx is not None:
            # Seed rows are already labeled: never spend budget on them, and count them as
            # covered so new picks add coverage relative to the seed.
            already_selected = np.unique(np.asarray(seed_idx, dtype=int))
            pool = np.arange(len(X)) if candidates is None else np.asarray(candidates, dtype=int)
            candidates = np.setdiff1d(pool, already_selected)
            if len(candidates) == 0:
                raise ValueError("seed_idx covers every candidate: nothing left to select")

        selected = select(
            scores,
            X,
            self.budget,
            strategy=self.strategy,
            value_weight=self.value_weight,
            coverage_weight=self.coverage_weight,
            candidates=candidates,
            already_selected=already_selected,
            random_state=self.random_state,
        )
        return SelectionResult(
            selected=np.asarray(selected, dtype=int),
            scores=scores,
            signals=dict(getattr(self.estimator, "_last_signals", {})),
            deduped=deduped,
            strategy=self.strategy,
            budget=resolve_budget(self.budget, len(X)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the pipeline configuration to a JSON-compatible dictionary.

        Returns:
            Dictionary with the embedder spec, estimator settings and
            selection hyper-parameters. It can be passed to
            :meth:`ValueSelectionPipeline.from_dict`.
        """
        return {
            "embedder": _embedder_spec(self.embedder),
            "estimator": {
                "weights": dict(self.estimator.weights),
                "normalize": self.estimator.normalize,
                "k": self.estimator.k,
                "n_folds": self.estimator.n_folds,
                "proxy": self.estimator.proxy,
            },
            "budget": self.budget,
            "strategy": self.strategy,
            "dedupe_threshold": self.dedupe_threshold,
            "value_weight": self.value_weight,
            "coverage_weight": self.coverage_weight,
            "random_state": self.random_state,
        }

    @classmethod
    def from_dict(
        cls, config: dict[str, Any], embedder: Embedder | None = None
    ) -> ValueSelectionPipeline:
        """Rebuild a pipeline from a serialized configuration.

        Arguments:
            config: Dictionary previously returned by :meth:`to_dict`.
            embedder: Optional pre-built embedder. When omitted, the embedder
                is rebuilt from ``config["embedder"]`` with
                :func:`build_embedder`.

        Returns:
            A configured :class:`ValueSelectionPipeline`.
        """
        estimator_cfg = dict(config.get("estimator", {}))
        estimator = ValueEstimator(
            weights=estimator_cfg.get("weights"),
            normalize=estimator_cfg.get("normalize", "rank"),
            k=int(estimator_cfg.get("k", 10)),
            n_folds=int(estimator_cfg.get("n_folds", 5)),
            proxy=estimator_cfg.get("proxy", DEFAULT_PROXY),
        )
        if embedder is None:
            embedder = build_embedder(config["embedder"])
        return cls(
            embedder=embedder,
            estimator=estimator,
            budget=config.get("budget", 0.1),
            strategy=config.get("strategy", "facility_location"),
            dedupe_threshold=config.get("dedupe_threshold"),
            value_weight=float(config.get("value_weight", 1.0)),
            coverage_weight=float(config.get("coverage_weight", DEFAULT_COVERAGE_WEIGHT)),
            random_state=int(config.get("random_state", 0)),
        )
