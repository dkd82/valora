"""Download the five publication datasets, embed pool and test, print dataset statistics.

    python prepare.py --root data

Embeddings use the library default model (multilingual-e5-base) and are cached as .npy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import datasets as ds  # noqa: E402

from valora import SentenceTransformerEmbedder  # noqa: E402


def stats(name, pool, test, X):
    counts = pool["label"].value_counts()
    # Lexical near-duplicates (E5 similarities are compressed near 1, so they overstate them).
    tfidf = TfidfVectorizer(sublinear_tf=True).fit_transform(pool["text"])
    sims = (tfidf @ tfidf.T).toarray()
    np.fill_diagonal(sims, -1)
    nearest = sims.max(axis=1)
    return {
        "dataset": name,
        "license": ds.LICENSES[name],
        "lang": ds.LANGS[name],
        "pool": len(pool),
        "test": len(test),
        "classes": int(counts.size),
        "smallest_class_pool": int(counts.min()),
        "largest_class_pool": int(counts.max()),
        "imbalance_ratio": round(float(counts.max() / counts.min()), 1),
        "exact_duplicates_pool_pct": round(100 * (1 - pool["text"].nunique() / len(pool)), 2),
        "near_dup_pool_pct_tfidf>=0.8": round(100 * float((nearest >= 0.8).mean()), 1),
        "test_texts_also_in_pool_pct": round(
            100 * float(test["text"].isin(set(pool["text"])).mean()), 2
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root = Path(args.root)
    emb = SentenceTransformerEmbedder(device=args.device)
    rows = []
    for name in ds.NAMES:
        pool, test = ds.load(name, root)
        for part, df in (("pool", pool), ("test", test)):
            path = root / f"emb_{name}_{part}.npy"
            if not path.exists():
                np.save(path, emb.embed_normed(df["text"].tolist()).astype(np.float32))
            df.to_parquet(root / f"{name}_{part}.parquet")
        X = np.load(root / f"emb_{name}_pool.npy")
        rows.append(stats(name, pool, test, X))
        print(rows[-1], flush=True)
    (root / "dataset_stats.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
