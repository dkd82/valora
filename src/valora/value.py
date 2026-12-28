from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import minmax_scale

from .signals import difficulty, label_noise, representativeness

__all__ = ["ValueEstimator", "DEFAULT_WEIGHTS"]

DEFAULT_WEIGHTS = {
    "difficulty": 0.60,
    "representativeness": 0.15,
    "label_noise": 0.25,
}


class ValueEstimator:
    """Combine per-example signals into a single, comparable value score.

    The score estimates how much an example is worth labelling / keeping, using
    only embeddings and a cheap proxy. No target model is trained here, which is
    what makes valora's valuation cheap enough to run before any fine-tuning.

    Parameters
    ----------
    weights:
        Relative weight of each signal. Signals that cannot be computed (e.g.
        ``label_noise`` when no labels are available) are dropped and the
        remaining weights are renormalized.
    normalize:
        ``"rank"`` (default, robust to outliers) or ``"minmax"``.
    k:
        Neighborhood size for the k-NN based signals.
    n_folds:
        Folds for the out-of-fold difficulty proxy.
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        normalize: str = "rank",
        k: int = 10,
        n_folds: int = 5,
        proxy: str = "linear",
    ):
        if normalize not in {"rank", "minmax"}:
            raise ValueError("normalize must be 'rank' or 'minmax'")
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.normalize = normalize
        self.k = k
        self.n_folds = n_folds
        self.proxy = proxy

    def _normalize(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        n = len(v)
        if n <= 1:
            return np.ones(n, dtype=np.float64)
        if self.normalize == "rank":
            return (rankdata(v) - 1.0) / (n - 1.0)
        return np.asarray(minmax_scale(v), dtype=np.float64)

    def compute_signals(
        self,
        X: np.ndarray,
        labels: np.ndarray | None = None,
        seed_idx: np.ndarray | None = None,
        label_coverage: str = "full",
    ) -> dict[str, np.ndarray]:
        """Compute the available signals.

        ``label_coverage="full"`` means labels are known for every row (data
        curation); ``"seed_only"`` means only ``seed_idx`` rows are labeled
        (active learning), so ``label_noise`` is unavailable and difficulty is
        the proxy uncertainty outside the seed.
        """
        X = np.asarray(X, dtype=np.float64)
        if label_coverage not in {"full", "seed_only"}:
            raise ValueError("label_coverage must be 'full' or 'seed_only'")
        raw: dict[str, np.ndarray] = {
            "representativeness": representativeness(X, k=self.k),
        }
        if label_coverage == "seed_only":
            if seed_idx is None:
                raise ValueError("label_coverage='seed_only' requires seed_idx")
            mask = np.zeros(len(X), dtype=bool)
            mask[np.asarray(seed_idx, dtype=int)] = True
            raw["difficulty"] = difficulty(
                X,
                labels=labels,
                seed_idx=seed_idx,
                k=self.k,
                n_folds=self.n_folds,
                label_mask=mask,
                proxy=self.proxy,
            )
        elif labels is not None or seed_idx is not None:
            raw["difficulty"] = difficulty(
                X,
                labels=labels,
                seed_idx=seed_idx,
                k=self.k,
                n_folds=self.n_folds,
                proxy=self.proxy,
            )
            if labels is not None:
                raw["label_noise"] = label_noise(X, labels, k=self.k)
        return raw

    def score(
        self,
        X: np.ndarray,
        labels: np.ndarray | None = None,
        seed_idx: np.ndarray | None = None,
        label_coverage: str = "full",
    ) -> np.ndarray:
        """Return the value score in ``[0, 1]`` for every row of ``X``."""
        raw = self.compute_signals(
            X, labels=labels, seed_idx=seed_idx, label_coverage=label_coverage
        )

        total_weight = sum(self.weights.get(name, 0.0) for name in raw)
        if total_weight <= 0.0:
            raise ValueError("no signal with a positive weight could be computed")

        value = np.zeros(len(X), dtype=np.float64)
        for name, signal in raw.items():
            w = self.weights.get(name, 0.0)
            if w > 0.0:
                value += (w / total_weight) * self._normalize(signal)
        self._last_signals = raw
        return value
