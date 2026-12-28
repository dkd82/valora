"""valora — data value for the LLM/agent era.

Embedding-based example valuation and active selection, without retraining the
target model. One primitive (a per-example value score) composes into reusable
building blocks across the data-centric lifecycle.
"""

from __future__ import annotations

from .dedupe import dedupe
from .embed import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from .pipeline import SelectionResult, ValueSelectionPipeline, build_embedder
from .select import resolve_budget, select
from .signals import difficulty, label_noise, representativeness
from .value import DEFAULT_WEIGHTS, ValueEstimator

__version__ = "0.1.2"

__all__ = [
    "Embedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "ValueEstimator",
    "DEFAULT_WEIGHTS",
    "ValueSelectionPipeline",
    "SelectionResult",
    "build_embedder",
    "select",
    "resolve_budget",
    "dedupe",
    "representativeness",
    "difficulty",
    "label_noise",
    "__version__",
]
