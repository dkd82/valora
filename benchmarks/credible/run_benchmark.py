"""Run the credible benchmark (protocol: PROTOCOL.md). One task = one (dataset, draw).

    python run_benchmark.py --root data --llm llm_scores --out results --draws 20 --workers 20

Every strategy of a draw starts from the same labeled seed (paired design).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import datasets as ds  # noqa: E402
from adaptive import adaptive_coverage_weight, proxy_reliability  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from valora import HashingEmbedder, ValueEstimator, select  # noqa: E402

SEED_PER_CLASS, BATCH, ROUNDS = 2, 50, 9
STRATEGIES = [
    "random", "uncertainty", "diversity", "mix_unc_div",
    "valora_strong", "valora_weak", "proxy_unc_strong", "proxy_unc_weak",
    "llm_0shot", "llm_5shot",
]


class Data:
    """Everything a task needs for one dataset, loaded once per process."""

    cache: dict = {}

    def __init__(self, name, root, llm_dir):
        pool = pd.read_parquet(root / f"{name}_pool.parquet")
        test = pd.read_parquet(root / f"{name}_test.parquet")
        self.texts = pool["text"].tolist()
        self.y = pool["label"].to_numpy()
        self.test_y = test["label"].to_numpy()
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                              strip_accents="unicode")
        self.xp = vec.fit_transform(self.texts)
        self.xt = vec.transform(test["text"].tolist())
        self.E = np.load(root / f"emb_{name}_pool.npy").astype(np.float64)
        self.H = HashingEmbedder(dim=256).embed_normed(self.texts)
        small = root / f"emb_{name}_pool_e5small.npy"
        self.E2 = np.load(small).astype(np.float64) if small.exists() else None
        self.llm = {}
        for shots, key in ((0, "llm_0shot"), (5, "llm_5shot")):
            path = llm_dir / f"{name}__shots{shots}.npy"
            if path.exists():
                self.llm[key] = np.load(path)

    @classmethod
    def get(cls, name, root, llm_dir):
        if name not in cls.cache:
            cls.cache[name] = cls(name, root, llm_dir)
        return cls.cache[name]


def fit_target(d, labeled):
    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0)
    return model.fit(d.xp[labeled], d.y[labeled])


def entropy(model, d, idx):
    p = np.clip(model.predict_proba(d.xp[idx]), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def coverage_pick(X, candidates, labeled, k, seed):
    zeros = np.zeros(len(X))
    return np.asarray(select(zeros, X, k, strategy="facility_location", value_weight=0.0,
                             coverage_weight=1.0, candidates=candidates,
                             already_selected=labeled, random_state=seed))


def proxy_scores(X, y, labeled, proxy):
    est = ValueEstimator(proxy=proxy, weights={"difficulty": 1.0})
    return est.score(X, labels=y, seed_idx=labeled, label_coverage="seed_only")


def pick(strategy, d, labeled, unlabeled, model, rnd, draw):
    seed = 7919 * draw + rnd
    if strategy == "random":
        return np.random.default_rng(seed).choice(unlabeled, size=BATCH, replace=False)
    if strategy == "uncertainty":
        return unlabeled[np.argsort(-entropy(model, d, unlabeled))[:BATCH]]
    if strategy == "diversity":
        return coverage_pick(d.E, unlabeled, labeled, BATCH, seed)
    if strategy == "mix_unc_div":
        top = unlabeled[np.argsort(-entropy(model, d, unlabeled))[: 5 * BATCH]]
        return coverage_pick(d.E, top, labeled, BATCH, seed)
    if strategy == "valora_strong":
        scores = ValueEstimator().score(d.E, labels=d.y, seed_idx=labeled,
                                        label_coverage="seed_only")
        return np.asarray(select(scores, d.E, BATCH, candidates=unlabeled,
                                 already_selected=labeled, random_state=seed))
    if strategy == "diversity_hash":
        # Coverage only, on the platform's hashing embeddings (value_weight = 0 in the platform).
        return coverage_pick(d.H, unlabeled, labeled, BATCH, seed)
    if strategy == "valora_e5small":
        scores = ValueEstimator().score(d.E2, labels=d.y, seed_idx=labeled,
                                        label_coverage="seed_only")
        return np.asarray(select(scores, d.E2, BATCH, candidates=unlabeled,
                                 already_selected=labeled, random_state=seed))
    if strategy == "diversity_e5small":
        return coverage_pick(d.E2, unlabeled, labeled, BATCH, seed)
    if strategy == "valora_platform":
        # What the web platform runs by default: hashing embeddings (256 d) + linear proxy.
        scores = ValueEstimator().score(d.H, labels=d.y, seed_idx=labeled,
                                        label_coverage="seed_only")
        return np.asarray(select(scores, d.H, BATCH, candidates=unlabeled,
                                 already_selected=labeled, random_state=seed))
    if strategy == "valora_weak":
        scores = ValueEstimator(proxy="knn").score(d.H, labels=d.y, seed_idx=labeled,
                                                   label_coverage="seed_only")
        return np.asarray(select(scores, d.H, BATCH, candidates=unlabeled,
                                 already_selected=labeled, random_state=seed))
    if strategy.startswith("valora_cov") or strategy.startswith("valora_adapt_"):
        scores = ValueEstimator().score(d.E, labels=d.y, seed_idx=labeled,
                                        label_coverage="seed_only")
        if strategy.startswith("valora_cov"):
            weight = float(strategy[len("valora_cov"):])
        else:
            lo, hi = (float(v) for v in strategy[len("valora_adapt_"):].split("_"))
            weight = adaptive_coverage_weight(proxy_reliability(d.E, d.y, labeled), lo, hi)
        return np.asarray(select(scores, d.E, BATCH, candidates=unlabeled,
                                 coverage_weight=weight, already_selected=labeled,
                                 random_state=seed))
    if strategy in ("proxy_unc_strong", "proxy_unc_weak"):
        strong = strategy.endswith("strong")
        scores = proxy_scores(d.E if strong else d.H, d.y, labeled, "linear" if strong else "knn")
        return unlabeled[np.argsort(-scores[unlabeled])[:BATCH]]
    if strategy in d.llm:
        return unlabeled[np.argsort(-d.llm[strategy][unlabeled], kind="stable")[:BATCH]]
    raise KeyError(strategy)


def run_task(args):
    name, draw, root, llm_dir, out, strategies = args
    path = Path(out) / name / f"draw{draw:02d}.json"
    if path.exists():
        return str(path)
    t0 = time.time()
    d = Data.get(name, Path(root), Path(llm_dir))
    rng = np.random.default_rng(1000 + draw)
    seed = np.concatenate([
        rng.choice(np.flatnonzero(d.y == c), size=min(SEED_PER_CLASS, (d.y == c).sum()),
                   replace=False)
        for c in np.unique(d.y)])
    curves = {}
    for strategy in strategies:
        if strategy.startswith("llm") and strategy not in d.llm:
            continue
        labeled = seed.copy()
        curve = []
        for rnd in range(ROUNDS + 1):
            model = fit_target(d, labeled)
            curve.append(float(f1_score(d.test_y, model.predict(d.xt), average="macro")))
            if rnd == ROUNDS:
                break
            unlabeled = np.setdiff1d(np.arange(len(d.y)), labeled)
            labeled = np.union1d(labeled, pick(strategy, d, labeled, unlabeled, model, rnd, draw))
        curves[strategy] = curve
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "dataset": name,
        "draw": draw,
        "n_labels": [len(seed) + BATCH * r for r in range(ROUNDS + 1)],
        "curves": curves, "seconds": round(time.time() - t0, 1)}))
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--llm", default="llm_scores")
    ap.add_argument("--out", default="results")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--strategies", nargs="*", default=STRATEGIES)
    args = ap.parse_args()
    names = args.only or ds.NAMES
    tasks = [
        (n, r, args.root, args.llm, args.out, args.strategies)
        for r in range(args.draws)
        for n in names
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, p in enumerate(ex.map(run_task, tasks), 1):
            print(f"[{i}/{len(tasks)}] {p}", flush=True)


if __name__ == "__main__":
    main()
