"""Per-example value estimation for valora.

The :class:`ValueEstimator` combines the per-example signals from
:mod:`valora.signals` into one comparable score in ``[0, 1]``. It answers a
single question: how valuable is each example to label, keep or remove, using
only embeddings, a cheap proxy and optional labels. No target model is trained.

Signals are normalized (rank or min-max) and combined with configurable
weights. Signals that cannot be computed in the selected label coverage mode
are dropped and the remaining weights are renormalized automatically.

Label coverage modes:

- ``"full"``: labels are known for every row (dataset curation). Computes
  representativeness, out-of-fold proxy difficulty and label noise.
- ``"seed_only"``: only ``seed_idx`` rows are labeled (active learning).
  Computes representativeness and seed-proxy difficulty; label noise is not
  available.
- Without labels and without a seed: only representativeness is computed.

Example:
    >>> est = ValueEstimator()
    >>> scores = est.score(X, labels=y, seed_idx=seed_idx, label_coverage="seed_only")
    >>> scores.shape
    (n,)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import minmax_scale

from .signals import DEFAULT_PROXY, difficulty, label_noise, representativeness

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

    Parameters:
        weights: Relative weight of each signal. Signals that cannot be
            computed (for example ``label_noise`` when no labels are available)
            are dropped and the remaining weights are renormalized. Defaults to
            ``DEFAULT_WEIGHTS``.
        normalize: ``"rank"`` (default, robust to outliers) or ``"minmax"``.
        k: Neighborhood size for the k-NN based signals.
        n_folds: Folds for the out-of-fold difficulty proxy.
        proxy: Proxy classifier family used by ``difficulty``, either
            ``"linear"`` or ``"knn"``.
    """

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        normalize: str = "rank",
        k: int = 10,
        n_folds: int = 5,
        proxy: str = DEFAULT_PROXY,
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
        """Compute the available raw signals for every row.

        Arguments:
            X: Embedding matrix shaped ``(n, d)``.
            labels: Label array aligned with ``X``.
            seed_idx: Indices of labeled seed examples for active learning.
            label_coverage: ``"full"`` when labels are known for every row
                (data curation), ``"seed_only"`` when only ``seed_idx`` rows are
                labeled (active learning). In ``"seed_only"`` mode
                ``label_noise`` is unavailable and difficulty is the proxy
                uncertainty outside the seed.

        Returns:
            Dictionary mapping signal names (``representativeness``,
            ``difficulty``, ``label_noise``) to arrays shaped ``(n,)``.

        Raises:
            ValueError: If ``label_coverage`` is invalid, or if
                ``label_coverage="seed_only"`` is used without ``seed_idx``.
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
        """Return the value score in ``[0, 1]`` for every row of ``X``.

        The last computed raw signals are stored in ``_last_signals`` for
        inspection or downstream use.

        Arguments:
            X: Embedding matrix shaped ``(n, d)``.
            labels: Label array aligned with ``X``.
            seed_idx: Indices of labeled seed examples for active learning.
            label_coverage: Label availability mode, ``"full"`` or
                ``"seed_only"``.

        Returns:
            Array shaped ``(n,)`` with normalized values in ``[0, 1]``.

        Raises:
            ValueError: If no signal with a positive weight could be computed.
        """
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
