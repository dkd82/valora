from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np

__all__ = ["Embedder", "HashingEmbedder", "SentenceTransformerEmbedder"]


class Embedder(ABC):
    """Turn raw samples into dense semantic vectors.

    Every data-centric building block in valora operates on this common
    representation, so any embedder (local model, API, custom) can be plugged in.
    """

    @property
    @abstractmethod
    def dim(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def embed(self, samples) -> np.ndarray:
        raise NotImplementedError

    def embed_normed(self, samples) -> np.ndarray:
        """Embed and L2-normalize, so cosine similarity is a dot product."""
        return l2_normalize(self.embed(samples))


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return x / norms


class HashingEmbedder(Embedder):
    """Dependency-free, deterministic embedder based on the hashing trick.

    Useful as a zero-dependency default and for tests. It captures lexical
    overlap (unigrams + bigrams) with a fixed random projection; it is not a
    semantic model, but it behaves like one for the purposes of the API and of
    fast reproducibility checks.
    """

    def __init__(self, dim: int = 256, ngrams: int = 2, seed: int = 0):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = int(dim)
        self._ngrams = int(ngrams)
        self._seed = int(seed)

    @property
    def dim(self) -> int:
        return self._dim

    def _tokens(self, text: str) -> list[str]:
        words = str(text).lower().split()
        tokens = list(words)
        for n in range(2, self._ngrams + 1):
            tokens.extend(
                " ".join(words[i : i + n]) for i in range(len(words) - n + 1)
            )
        return tokens

    def _bucket(self, token: str) -> int:
        key = f"{self._seed}:{token}".encode("utf-8")
        h = hashlib.blake2b(key, digest_size=8).digest()
        return int.from_bytes(h, "big") % self._dim

    def embed(self, samples) -> np.ndarray:
        samples = [samples] if isinstance(samples, str) else list(samples)
        out = np.zeros((len(samples), self._dim), dtype=np.float64)
        for row, text in enumerate(samples):
            for token in self._tokens(text):
                out[row, self._bucket(token)] += 1.0
        return out


class SentenceTransformerEmbedder(Embedder):
    """Embedder backed by any sentence-transformers model (optional dependency).

    Install with ``pip install valora-dc[embed]``.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "SentenceTransformerEmbedder requires sentence-transformers. "
                "Install with: pip install valora-dc[embed]"
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, samples) -> np.ndarray:
        samples = [samples] if isinstance(samples, str) else list(samples)
        vecs = self._model.encode(samples, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float64)
