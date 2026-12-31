"""Run the "Vérifier" study (protocol: PROTOCOL.md).

    python run.py tune    --root data --out results      # MASSIVE only: choose the Valora method
    python run.py publish --root data --out results      # publication datasets, after SELECTION

``publish`` refuses to start unless ``results/selection.json`` is committed in git, so the
choice cannot be made after seeing publication results.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifier_lib as vl  # noqa: E402

TUNING = ["massive_fr", "massive_en"]
PUBLICATION = ["tweets_fr", "alloprof_fr", "clinc150", "banking77", "bitext_en"]
N_DRAWS = 20
_CACHE: dict = {}


def load(root: Path, name: str):
    if name not in _CACHE:
        pool = pd.read_parquet(root / f"{name}_pool.parquet")
        X = np.load(root / f"emb_{name}.npy").astype(np.float64)
        y = pool["label"].astype(str).to_numpy()
        nb = vl.neighbor_classes(pool["text"].tolist(), y)
        llm = root / f"llm_{name}.npz"
        L = None
        if llm.exists():
            z = np.load(llm, allow_pickle=True)
            L = (z["probs"], list(z["classes"]))
        _CACHE[name] = (X, y, nb, L)
    return _CACHE[name]


def one_task(args):
    root, split, name, mode, rate, draw, selected = args
    X, y, nb, L = load(Path(root), name)
    seed = vl.draw_seed(split, draw, mode, rate)
    noisy, err = vl.corrupt(y, mode, rate, seed, nb)
    tb_seed = np.random.SeedSequence(seed.entropy + [99])
    tiebreak = np.random.default_rng(tb_seed).permutation(len(y))
    rand_score = np.random.default_rng(np.random.SeedSequence(seed.entropy + [98])).random(len(y))

    scores = {}
    if split == "tuning":
        scores.update(vl.valora_scores(X, noisy, with_variants=True))
    else:
        v = vl.valora_scores(X, noisy, with_variants=True)
        scores.update({k: v[k] for k in ("label_noise", "difficulty", "valora_full")})
        scores["valora_selected"] = v[selected]
        P, classes = vl.lr_pred_probs(X, noisy)
        scores["lr_oof"] = 1.0 - P[np.arange(len(noisy)), np.searchsorted(classes, noisy)]
        scores["cleanlab"] = vl.cleanlab_scores(P, classes, noisy)
        if L is not None:
            scores["llm_local"] = vl.llm_scores_for(L[0], L[1], noisy)
        scores["random"] = rand_score
    rows = []
    for method, sc in scores.items():
        order = vl.ranking(sc, tiebreak)
        rows.append(dict(
            split=split, dataset=name, mode=mode, rate=rate, draw=draw, method=method,
            n=len(y), n_err=int(err.sum()),
            r5=vl.recall_at(order, err, 0.05), r10=vl.recall_at(order, err, 0.10),
            p100=vl.precision_at(order, err, 100),
        ))
    return rows


def run(split, datasets, args, selected=None):
    root = Path(args.root)
    tasks = [
        (str(root), split, name, mode, rate, draw, selected)
        for name in datasets for mode in vl.MODES for rate in vl.RATES for draw in range(N_DRAWS)
    ]
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(one_task, tasks, chunksize=1), 1):
            rows.extend(r)
            if i % 20 == 0:
                print(f"{i}/{len(tasks)} tasks", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"raw_{split}.csv", index=False)
    print("wrote", out / f"raw_{split}.csv", len(df), "rows")


def is_committed(path: Path) -> bool:
    here = path.resolve()
    r = subprocess.run(["git", "ls-files", "--error-unmatch", str(here)], cwd=here.parent,
                       capture_output=True)
    d = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(here)], cwd=here.parent)
    return r.returncode == 0 and d.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "publish"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    if args.stage == "tune":
        run("tuning", TUNING, args)
        return
    sel = Path(args.out) / "selection.json"
    if not sel.exists() or not is_committed(sel):
        sys.exit("results/selection.json must exist and be committed before publishing results")
    selected = json.loads(sel.read_text())["selected"]
    print("selected Valora method:", selected)
    run("publication", PUBLICATION, args, selected)


if __name__ == "__main__":
    main()
