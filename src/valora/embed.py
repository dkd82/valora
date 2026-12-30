"""Embedding backends for valora.

Every data-centric building block in valora operates on dense numeric vectors.
This module defines the common :class:`Embedder` interface and two built-in
implementations:

- :class:`Embedder`: abstract base class for any embedder (local model, API,
  custom feature extractor). Subclasses only need to implement ``dim`` and
  ``embed``.
- :class:`HashingEmbedder`: dependency-free deterministic embedder based on the
  hashing trick with unigrams and bigrams. Useful for tests, baselines and
  lexical similarity without installing any model.
- :class:`SentenceTransformerEmbedder`: semantic embedder backed by any
  sentence-transformers model, available with the ``embed`` extra.
- :func:`l2_normalize`: utility used by :meth:`Embedder.embed_normed` so that
  cosine similarity becomes a dot product.

Example:
    >>> embedder = HashingEmbedder(dim=64)
    >>> X = embedder.embed_normed(["hello world", "hello there"])
    >>> X.shape
    (2, 64)
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np

__all__ = [
    "Embedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "DEFAULT_MODEL_NAME",
]

#: Default sentence-transformers model. Chosen on French and English tuning data (MASSIVE), see
#: benchmarks/results_step2/README.md. The previous default, all-MiniLM-L6-v2, is English-centric.
DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-base"


class Embedder(ABC):
    """Turn raw samples into dense semantic vectors.

    Every data-centric building block in valora operates on this common
    representation, so any embedder (local model, API, custom) can be plugged
    in. Implementations must expose their vector width through :attr:`dim` and
    return a 2D array from :meth:`embed`.

    Attributes:
        dim: Number of dimensions produced for each sample.
    """

    @property
    @abstractmethod
    def dim(self) -> int:
        """Return the number of features in an embedding vector."""
        raise NotImplementedError

    @abstractmethod
    def embed(self, samples) -> np.ndarray:
        """Embed samples into a 2D array shaped ``(n_samples, dim)``.

        Arguments:
            samples: An iterable of raw samples, or a single string.

        Returns:
            A two-dimensional NumPy array with one row per sample.
        """
        raise NotImplementedError

    def embed_normed(self, samples) -> np.ndarray:
        """Embed and L2-normalize, so cosine similarity is a dot product.

        Arguments:
            samples: An iterable of raw samples, or a single string.

        Returns:
            A float64 array shaped ``(n_samples, dim)`` with unit-norm rows.
            Zero vectors are left as zeros instead of producing NaNs.
        """
        return l2_normalize(self.embed(samples))


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Normalize each row of a 2D array to unit L2 norm.

    Arguments:
        x: Array shaped ``(n_rows, n_features)``.

    Returns:
        A float64 copy of ``x`` where every non-zero row has norm 1.0.
        Zero rows are kept as zeros.
    """
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return x / norms


class HashingEmbedder(Embedder):
    """Dependency-free, deterministic embedder based on the hashing trick.

    Useful as a zero-dependency default and for tests. It captures lexical
    overlap (unigrams and bigrams) with a fixed random projection. It is not a
    semantic model, but it behaves like one for the purposes of the API and of
    fast reproducibility checks.

    Arguments:
        dim: Number of dimensions in the output vectors. Must be positive.
        ngrams: Maximum n-gram size. ``1`` uses words only, ``2`` adds word
            bigrams, and so on.
        seed: Seed included in the hash key to vary the projection.

    Raises:
        ValueError: If ``dim`` is not positive.

    Example:
        >>> emb = HashingEmbedder(dim=32, ngrams=2)
        >>> emb.embed_normed(["cat sat", "dog sat"]).shape
        (2, 32)
    """

    def __init__(self, dim: int = 256, ngrams: int = 2, seed: int = 0):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = int(dim)
        self._ngrams = int(ngrams)
        self._seed = int(seed)

    @property
    def dim(self) -> int:
        """Return the configured embedding dimension."""
        return self._dim

    def _tokens(self, text: str) -> list[str]:
        words = str(text).lower().split()
        tokens = list(words)
        for n in range(2, self._ngrams + 1):
            tokens.extend(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))
        return tokens

    def _bucket(self, token: str) -> int:
        key = f"{self._seed}:{token}".encode("utf-8")
        h = hashlib.blake2b(key, digest_size=8).digest()
        return int.from_bytes(h, "big") % self._dim

    def embed(self, samples) -> np.ndarray:
        """Hash samples into sparse count vectors stored as dense rows.

        Arguments:
            samples: An iterable of values convertible to strings, or a single
                string.

        Returns:
            A float64 array shaped ``(n_samples, dim)`` counting the hashed
            occurrences of each token.
        """
        samples = [samples] if isinstance(samples, str) else list(samples)
        out = np.zeros((len(samples), self._dim), dtype=np.float64)
        for row, text in enumerate(samples):
            for token in self._tokens(text):
                out[row, self._bucket(token)] += 1.0
        return out


class SentenceTransformerEmbedder(Embedder):
    """Embedder backed by any sentence-transformers model (optional dependency).

    Install the ``embed`` extra to use it::

        pip install "valora-dc[embed]"

    The model is loaded once at construction time and reused for every call to
    :meth:`embed`. Embeddings are returned as float64 NumPy arrays.

    Arguments:
        model_name: Name or path of a sentence-transformers model. Defaults to
            :data:`DEFAULT_MODEL_NAME` (multilingual, MIT license).
        device: Optional device string (for example ``"cpu"`` or ``"cuda"``).
        prefix: Text prepended to every sample. ``None`` (default) picks the prefix the model
            expects: ``"query: "`` for E5 models, nothing otherwise. Pass ``""`` to disable it.

    Raises:
        ImportError: If sentence-transformers is not installed.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        prefix: str | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "SentenceTransformerEmbedder requires sentence-transformers. "
                "Install with: pip install valora-dc[embed]"
            ) from exc
        self.model_name = model_name
        self.device = device
        if prefix is None:
            prefix = "query: " if "e5" in model_name.lower().split("/")[-1] else ""
        self.prefix = prefix
        self._model = SentenceTransformer(model_name, device=device)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        """Return the dimensionality reported by the loaded model."""
        return self._dim

    def embed(self, samples) -> np.ndarray:
        """Encode samples with the loaded sentence-transformers model.

        Arguments:
            samples: An iterable of strings, or a single string.

        Returns:
            A float64 array shaped ``(n_samples, dim)``.
        """
        samples = [samples] if isinstance(samples, str) else list(samples)
        if self.prefix:
            samples = [self.prefix + sample for sample in samples]
        vecs = self._model.encode(samples, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float64)
