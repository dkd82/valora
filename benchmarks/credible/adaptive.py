"""Step 4 candidate: coverage weight adapted to the measured reliability of the proxy."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


def proxy_reliability(X, y, labeled, folds=2, seed=0):
    """Cross-validated macro-F1 (0..1) of a linear proxy fitted on the labeled rows only."""
    yl = np.asarray(y)[labeled]
    classes, counts = np.unique(yl, return_counts=True)
    keep = np.isin(yl, classes[counts >= folds])
    if keep.sum() < 2 * folds or len(np.unique(yl[keep])) < 2:
        return 0.0
    Xl, yl = np.asarray(X)[labeled][keep], yl[keep]
    pred = np.empty_like(yl)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(Xl, yl):
        if len(np.unique(yl[tr])) < 2:
            pred[te] = yl[tr][0]
            continue
        model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xl[tr], yl[tr])
        pred[te] = model.predict(Xl[te])
    return float(np.clip(f1_score(yl, pred, average="macro"), 0.0, 1.0))


def adaptive_coverage_weight(r, c_lo, c_hi):
    """Unreliable proxy (r=0) -> c_hi (more diversity); reliable proxy (r=1) -> c_lo."""
    return float(c_hi - (c_hi - c_lo) * r)
