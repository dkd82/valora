# ruff: noqa: E501
"""EXPLORATORY, post hoc (not part of the protocol, never changes the verdict).

The protocol fixes Cleanlab's input to the probabilities of a plain logistic regression
(``lr_pred_probs``). That model under-fits normalized e5 embeddings, which may handicap Cleanlab
and ``lr_oof`` against Valora's ``difficulty`` (standardized features). This script re-runs
Cleanlab and ``lr_oof`` with the standardized logistic regression of ``valora.signals`` on the
publication draws, to see whether the comparison depends on that choice.

    python exploratory_cleanlab_scaled.py --root data --out results
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as base  # noqa: E402
import verifier_lib as vl  # noqa: E402


def scaled_pred_probs(X, labels, n_folds=5):
    classes, counts = np.unique(labels, return_counts=True)
    folds = int(max(2, min(n_folds, counts.min())))
    P = np.zeros((len(labels), len(classes)))
    col = {c: j for j, c in enumerate(classes)}
    for tr, ev in StratifiedKFold(n_splits=folds, shuffle=True, random_state=0).split(X, labels):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=0))
        clf.fit(X[tr], labels[tr])
        proba = clf.predict_proba(X[ev])
        for j, c in enumerate(clf.classes_):
            P[np.ix_(ev, [col[c]])] = proba[:, [j]]
    return P, classes


def task(args):
    root, name, mode, rate, draw = args
    X, y, nb, _ = base.load(Path(root), name)
    seed = vl.draw_seed("publication", draw, mode, rate)
    noisy, err = vl.corrupt(y, mode, rate, seed, nb)
    tb = np.random.default_rng(np.random.SeedSequence(seed.entropy + [99])).permutation(len(y))
    P, classes = scaled_pred_probs(X, noisy)
    scores = {"cleanlab_scaled": vl.cleanlab_scores(P, classes, noisy),
              "lr_oof_scaled": 1.0 - P[np.arange(len(noisy)), np.searchsorted(classes, noisy)]}
    rows = []
    for m, s in scores.items():
        o = vl.ranking(s, tb)
        rows.append(dict(split="publication", dataset=name, mode=mode, rate=rate, draw=draw,
                         method=m, n=len(y), n_err=int(err.sum()), r5=vl.recall_at(o, err, 0.05),
                         r10=vl.recall_at(o, err, 0.10), p100=vl.precision_at(o, err, 100)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    tasks = [(a.root, n, m, r, d) for n in base.PUBLICATION for m in vl.MODES for r in vl.RATES
             for d in range(base.N_DRAWS)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(task, tasks) for r in rs]
    pd.DataFrame(rows).to_csv(Path(a.out) / "raw_exploratory_scaled.csv", index=False)


if __name__ == "__main__":
    main()
