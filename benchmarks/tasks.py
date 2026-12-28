"""Tasks used to validate selection strategies.

The default task is dependency-light (numpy + scikit-learn) so the benchmark is
reproducible anywhere. A real fine-tuning task (transformers + torch) is
available behind an optional import when the ``[nlp]`` extra is installed.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

__all__ = ["make_synthetic_pool", "train_eval", "make_hf_task"]


def _sample(rng, n, dim, duplicate_frac, boundary_frac, noise, proto_x1):
    n_dup = int(round(n * duplicate_frac))
    n_bnd = int(round(n * boundary_frac))
    n_gen = n - n_dup - n_bnd

    # Near-duplicate easy examples around a few prototypes far from the boundary.
    which = rng.integers(0, len(proto_x1), size=n_dup)
    X_dup = noise * 0.15 * rng.normal(size=(n_dup, dim))
    X_dup[:, 1] = proto_x1[which] + 0.05 * rng.normal(size=n_dup)

    # Informative boundary examples.
    X_bnd = noise * rng.normal(size=(n_bnd, dim))
    X_bnd[:, 1] = rng.uniform(-1.5, 0.5, size=n_bnd)

    # Generic examples.
    X_gen = noise * rng.normal(size=(n_gen, dim))
    X_gen[:, 1] = rng.normal(-0.5, 1.5, size=n_gen)

    return np.vstack([X_dup, X_bnd, X_gen])


def make_synthetic_pool(
    n: int = 6000,
    dim: int = 16,
    duplicate_frac: float = 0.5,
    boundary_frac: float = 0.30,
    noise: float = 0.35,
    n_prototypes: int = 3,
    seed: int = 0,
):
    """A pool that rewards information over volume.

    The pool deliberately contains many near-duplicate "easy" examples (cheap
    to sample, low information) next to informative boundary examples. The true
    decision rule is ``y = x1 > -0.5``. The test set is drawn i.i.d. from the
    same mixture, so it reflects the deployment distribution: representativeness
    and boundary coverage both matter, and duplicating the budget on near
    identical easy points is wasted.
    """
    rng = np.random.default_rng(seed)
    dim = int(dim)
    proto_x1 = np.linspace(-4.0, 4.0, n_prototypes)

    X = _sample(rng, n, dim, duplicate_frac, boundary_frac, noise, proto_x1)
    y = (X[:, 1] > -0.5).astype(int)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    n_test = max(1000, n // 2)
    X_test = _sample(rng, n_test, dim, duplicate_frac, boundary_frac, noise, proto_x1)
    y_test = (X_test[:, 1] > -0.5).astype(int)

    meta = {"true_threshold": -0.5, "dim": dim, "seed": seed}
    return X.astype(np.float64), y, X_test.astype(np.float64), y_test, meta


def train_eval(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 0,
) -> float:
    """Fit a cheap downstream model on the labelled subset and score it."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(scaler.transform(X_train), y_train)
    preds = clf.predict(scaler.transform(X_test))
    return float(np.mean(preds == y_test))


def make_hf_task(
    dataset: str = "sst2",
    model_name: str = "distilbert-base-uncased",
    max_len: int = 128,
    epochs: int = 3,
    seed: int = 0,
):
    """Return a task object that fine-tunes a real transformer (optional extra).

    Requires ``pip install valora-dc[nlp]``. Returns ``(pool, test, embed_texts)``
    where ``embed_texts`` maps raw texts to embeddings with the same model.
    """
    try:  # pragma: no cover - optional dependency
        from datasets import load_dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "make_hf_task requires the [nlp] extra: pip install valora-dc[nlp]"
        ) from exc

    ds = load_dataset("glue", dataset)  # pragma: no cover - optional
    tokenizer = AutoTokenizer.from_pretrained(model_name)  # pragma: no cover
    model = AutoModelForSequenceClassification.from_pretrained(  # pragma: no cover
        model_name, num_labels=2
    )

    def tokenize(batch):  # pragma: no cover
        return tokenizer(batch["sentence"], truncation=True, max_length=max_len)

    train = ds["train"].map(tokenize, batched=True)  # pragma: no cover
    valid = ds["validation"].map(tokenize, batched=True)  # pragma: no cover

    def evaluate(indices):  # pragma: no cover
        subset = train.select([int(i) for i in indices])
        args = TrainingArguments(
            output_dir=os.path.join(tempfile.gettempdir(), "valora-hf"),
            num_train_epochs=epochs,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=64,
            seed=seed,
            report_to=[],
            logging_strategy="no",
        )
        trainer = Trainer(model=model, args=args, train_dataset=subset)
        out = trainer.predict(valid)
        logits = np.asarray(out.predictions)
        return float(np.mean(logits.argmax(axis=1) == np.asarray(valid["label"])))

    return train, valid, evaluate  # pragma: no cover
