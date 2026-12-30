"""Tuning experiments on MASSIVE (fr-FR and en-US). TUNING DATA ONLY.

MASSIVE (AmazonScience/massive, CC BY 4.0) is used to choose library defaults: embedding model,
coverage weight, proxy, deduplication. It must never be used to publish results. The public
benchmark must use other datasets (see benchmarks/DATASETS.md).

Data: download the parquet files once, e.g.

    for l in fr-FR en-US; do for s in train test; do
      curl -L -o massive/$l/$s.parquet \
        "https://huggingface.co/datasets/AmazonScience/massive/resolve/refs%2Fconvert%2Fparquet/$l/$s/0000.parquet"
    done; done

Run (needs ``pip install valora-dc[embed] pandas pyarrow``):

    python benchmarks/tuning_massive.py embed  --data massive --cache cache
    python benchmarks/tuning_massive.py probe  --data massive --cache cache --out results_step2
    python benchmarks/tuning_massive.py select --data massive --cache cache --out results_step2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from valora import ValueEstimator, dedupe, select  # noqa: E402

# name -> (license, query prefix required by the model)
MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": ("Apache-2.0", ""),
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": ("Apache-2.0", ""),
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": ("Apache-2.0", ""),
    "intfloat/multilingual-e5-small": ("MIT", "query: "),
    "intfloat/multilingual-e5-base": ("MIT", "query: "),
    "BAAI/bge-m3": ("MIT", ""),
    "Qwen/Qwen3-Embedding-0.6B": ("Apache-2.0", ""),
}
LOCALES = ["fr-FR", "en-US"]
POOL, TEST = 3000, 2000


def load(data: Path, locale: str):
    """Fixed subsample, identical for every model."""
    rng = np.random.default_rng(0)
    train = pd.read_parquet(data / locale / "train.parquet")
    test = pd.read_parquet(data / locale / "test.parquet")
    train = train.iloc[rng.permutation(len(train))[:POOL]].reset_index(drop=True)
    test = test.iloc[rng.permutation(len(test))[:TEST]].reset_index(drop=True)
    return train, test


def cache_path(cache: Path, model: str, locale: str, part: str) -> Path:
    return cache / f"{model.replace('/', '__')}__{locale}__{part}.npy"


def cmd_embed(args):
    from sentence_transformers import SentenceTransformer

    data, cache = Path(args.data), Path(args.cache)
    cache.mkdir(exist_ok=True, parents=True)
    for model, (_, prefix) in MODELS.items():
        if args.only and args.only not in model:
            continue
        st = SentenceTransformer(model, device=args.device, trust_remote_code=False)
        for locale in LOCALES:
            train, test = load(data, locale)
            for part, df in (("pool", train), ("test", test)):
                path = cache_path(cache, model, locale, part)
                if path.exists():
                    continue
                texts = [prefix + t for t in df["utt"].tolist()]
                emb = st.encode(texts, batch_size=64, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False)
                np.save(path, emb.astype(np.float32))
                print("embedded", model, locale, part, emb.shape, flush=True)


def cmd_probe(args):
    """Linear probe: macro-F1 of a logistic regression on frozen embeddings at few labels."""
    data, cache = Path(args.data), Path(args.cache)
    rows = []
    for model, (lic, _) in MODELS.items():
        for locale in LOCALES:
            if not cache_path(cache, model, locale, "pool").exists():
                continue
            train, test = load(data, locale)
            Xp = np.load(cache_path(cache, model, locale, "pool"))
            Xt = np.load(cache_path(cache, model, locale, "test"))
            y, yt = train["intent"].to_numpy(), test["intent"].to_numpy()
            for per_class in (5, 20):
                scores = []
                for rep in range(args.reps):
                    rng = np.random.default_rng(100 + rep)
                    idx = np.concatenate([
                        rng.choice(np.flatnonzero(y == c), size=min(per_class, (y == c).sum()),
                                   replace=False) for c in np.unique(y)])
                    clf = LogisticRegression(max_iter=2000, C=10.0).fit(Xp[idx], y[idx])
                    scores.append(f1_score(yt, clf.predict(Xt), average="macro"))
                rows.append(dict(model=model, license=lic, locale=locale, per_class=per_class,
                                 dim=Xp.shape[1], f1_mean=np.mean(scores), f1_std=np.std(scores),
                                 reps=args.reps))
                print(rows[-1], flush=True)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(out / "embedding_probe.csv", index=False)


def run_curve(X, texts, y, Xtest_texts, ytest, strategy_fn, reps, seed_per_class, batch, rounds):
    """Active-learning curve with a TF-IDF + logistic regression target model."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, strip_accents="unicode")
    xp = vec.fit_transform(texts)
    xt = vec.transform(Xtest_texts)
    curves = []
    for rep in range(reps):
        rng = np.random.default_rng(1000 + rep)
        labeled = np.concatenate([
            rng.choice(np.flatnonzero(y == c), size=seed_per_class, replace=False)
            for c in np.unique(y)])
        curve = []
        for rnd in range(rounds + 1):
            model = LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=0
            ).fit(xp[labeled], y[labeled])
            curve.append(f1_score(ytest, model.predict(xt), average="macro"))
            if rnd == rounds:
                break
            unlabeled = np.setdiff1d(np.arange(len(y)), labeled)
            pick = strategy_fn(X, y, labeled, unlabeled, model, xp, batch, 5000 * rep + rnd)
            labeled = np.union1d(labeled, pick)
        curves.append(curve)
    return np.asarray(curves)


def s_random(X, y, labeled, unlabeled, model, xp, batch, seed):
    return np.random.default_rng(seed).choice(unlabeled, size=batch, replace=False)


def s_uncertainty(X, y, labeled, unlabeled, model, xp, batch, seed):
    p = np.clip(model.predict_proba(xp[unlabeled]), 1e-12, 1.0)
    entropy = -(p * np.log(p)).sum(axis=1)
    return unlabeled[np.argsort(-entropy)[:batch]]


def make_valora(proxy="linear", coverage_weight=2.0, dedupe_threshold=None, weights=None):
    def fn(X, y, labeled, unlabeled, model, xp, batch, seed):
        est = ValueEstimator(proxy=proxy, **({"weights": weights} if weights else {}))
        scores = est.score(X, labels=y, seed_idx=labeled, label_coverage="seed_only")
        cand = unlabeled
        if dedupe_threshold is not None:
            keep = dedupe(X, threshold=dedupe_threshold, scores=scores)
            cand = np.intersect1d(unlabeled, keep)
            if len(cand) < batch:
                cand = unlabeled
        return np.asarray(select(scores, X, batch, value_weight=1.0,
                                 coverage_weight=coverage_weight, candidates=cand,
                                 already_selected=labeled, random_state=seed))
    return fn


def cmd_select(args):
    data, cache = Path(args.data), Path(args.cache)
    variants = json.loads(args.variants)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for locale in args.locales:
        train, test = load(data, locale)
        pool_n = args.pool
        texts = train["utt"].tolist()[:pool_n]
        y = train["scenario"].to_numpy()[:pool_n]
        X = np.load(cache_path(cache, args.model, locale, "pool"))[:pool_n].astype(np.float64)
        if args.dup_frac > 0:
            # Simulated redundancy: copy rows drawn from a small "popular" subset (10% of rows).
            rng = np.random.default_rng(7)
            popular = rng.choice(len(y), size=max(1, len(y) // 10), replace=False)
            extra = rng.choice(popular, size=int(len(y) * args.dup_frac), replace=True)
            X = np.vstack([X, X[extra]])
            texts = texts + [texts[i] for i in extra]
            y = np.concatenate([y, y[extra]])
        for name, spec in variants.items():
            fn = {"random": s_random, "uncertainty": s_uncertainty}.get(spec.get("kind"))
            if fn is None:
                fn = make_valora(**{k: v for k, v in spec.items() if k != "kind"})
            curves = run_curve(X, texts, y, test["utt"].tolist(), test["scenario"].to_numpy(),
                               fn, args.reps, args.seed_per_class, args.batch, args.rounds)
            np.save(out / f"curve__{args.tag}__{locale}__{name}.npy", curves)
            rows.append(dict(tag=args.tag, locale=locale, variant=name, final=curves[:, -1].mean(),
                             auc=curves.mean(axis=1).mean(), final_std=curves[:, -1].std(),
                             reps=args.reps))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / f"selection__{args.tag}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("embed", "probe", "select"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="massive")
        p.add_argument("--cache", default="cache")
        p.add_argument("--out", default="results_step2")
        p.add_argument("--device", default="cpu")
        p.add_argument("--only", default=None)
        p.add_argument("--reps", type=int, default=10)
        p.add_argument(
            "--model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        p.add_argument("--locales", nargs="+", default=["fr-FR"])
        p.add_argument("--pool", type=int, default=1500)
        p.add_argument("--seed-per-class", type=int, default=3)
        p.add_argument("--batch", type=int, default=60)
        p.add_argument("--rounds", type=int, default=5)
        p.add_argument("--dup-frac", type=float, default=0.0)
        p.add_argument("--tag", default="run")
        p.add_argument("--variants", default='{"random":{"kind":"random"}}')
    args = ap.parse_args()
    {"embed": cmd_embed, "probe": cmd_probe, "select": cmd_select}[args.cmd](args)


if __name__ == "__main__":
    main()
