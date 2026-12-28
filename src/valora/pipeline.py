from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .dedupe import dedupe
from .embed import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from .select import resolve_budget, select
from .value import ValueEstimator

__all__ = ["ValueSelectionPipeline", "SelectionResult", "build_embedder"]


@dataclass
class SelectionResult:
    """Outcome of a pipeline run. ``selected`` indexes the input samples."""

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
    for name in ("model_name", "ngrams", "seed"):
        if hasattr(embedder, name):
            spec[name] = getattr(embedder, name)
        elif hasattr(embedder, "_" + name):
            spec[name] = getattr(embedder, "_" + name)
    return spec


def build_embedder(spec: dict[str, Any]) -> Embedder:
    """Reconstruct an embedder from its serialized spec."""
    cls = spec.get("class")
    if cls == "HashingEmbedder":
        return HashingEmbedder(
            dim=int(spec.get("dim", 256)),
            ngrams=int(spec.get("ngrams", 2)),
            seed=int(spec.get("seed", 0)),
        )
    if cls == "SentenceTransformerEmbedder":
        return SentenceTransformerEmbedder(spec.get("model_name", "all-MiniLM-L6-v2"))
    raise ValueError(f"cannot rebuild embedder of class {cls!r}")


@dataclass
class ValueSelectionPipeline:
    """Composable pipeline: embed -> score value -> (dedupe) -> select.

    Everything upstream of the embedder is data-agnostic and everything
    downstream is model-agnostic: the target model is never trained to run the
    pipeline, which is the "value without retraining" promise.
    """

    embedder: Embedder
    estimator: ValueEstimator = field(default_factory=ValueEstimator)
    budget: int | float = 0.1
    strategy: str = "facility_location"
    dedupe_threshold: float | None = None
    value_weight: float = 1.0
    coverage_weight: float = 2.0
    random_state: int = 0

    def run(
        self,
        samples,
        labels: np.ndarray | None = None,
        seed_idx: np.ndarray | None = None,
        label_coverage: str = "full",
    ) -> SelectionResult:
        X = self.embedder.embed_normed(samples)
        scores = self.estimator.score(
            X, labels=labels, seed_idx=seed_idx, label_coverage=label_coverage
        )

        deduped = None
        candidates = None
        if self.dedupe_threshold is not None:
            deduped = dedupe(X, threshold=self.dedupe_threshold, scores=scores)
            candidates = deduped

        selected = select(
            scores,
            X,
            self.budget,
            strategy=self.strategy,
            value_weight=self.value_weight,
            coverage_weight=self.coverage_weight,
            candidates=candidates,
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
        estimator_cfg = dict(config.get("estimator", {}))
        estimator = ValueEstimator(
            weights=estimator_cfg.get("weights"),
            normalize=estimator_cfg.get("normalize", "rank"),
            k=int(estimator_cfg.get("k", 10)),
            n_folds=int(estimator_cfg.get("n_folds", 5)),
            proxy=estimator_cfg.get("proxy", "linear"),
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
            coverage_weight=float(config.get("coverage_weight", 2.0)),
            random_state=int(config.get("random_state", 0)),
        )
