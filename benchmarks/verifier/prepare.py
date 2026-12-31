"""Download the datasets of the "Vérifier" study and embed the pools (multilingual-e5-base).

    python prepare.py --root data

MASSIVE (tuning only) comes from the same parquet conversion used in ../tuning_massive.py.
Publication datasets reuse ../credible/datasets.py (same fixed 3000-text pools).
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parent / "credible"))

import datasets as ds  # noqa: E402

from valora import SentenceTransformerEmbedder  # noqa: E402

MASSIVE_URL = (
    "https://huggingface.co/datasets/AmazonScience/massive/resolve/"
    "refs%2Fconvert%2Fparquet/{loc}/train/0000.parquet"
)
TUNING = {"massive_fr": "fr-FR", "massive_en": "en-US"}
PUBLICATION = ["tweets_fr", "alloprof_fr", "clinc150", "banking77", "bitext_en"]
POOL = 3000


def load_massive(root: Path, locale: str) -> pd.DataFrame:
    path = root / "massive" / f"{locale}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        req = urllib.request.Request(MASSIVE_URL.format(loc=locale),
                                     headers={"User-Agent": "valora-benchmark"})
        path.write_bytes(urllib.request.urlopen(req, timeout=300).read())
    df = pd.read_parquet(path)
    rng = np.random.default_rng(0)
    df = df.iloc[rng.permutation(len(df))[:POOL]].reset_index(drop=True)
    return pd.DataFrame({"text": df["utt"], "label": df["intent"].astype(str)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(exist_ok=True, parents=True)
    emb = SentenceTransformerEmbedder(device=args.device)
    pools = {name: load_massive(root, loc) for name, loc in TUNING.items()}
    for name in PUBLICATION:
        pools[name] = ds.load(name, root / "src")[0]
    for name, pool in pools.items():
        pool.to_parquet(root / f"{name}_pool.parquet")
        out = root / f"emb_{name}.npy"
        if not out.exists():
            np.save(out, emb.embed_normed(pool["text"].tolist()).astype(np.float32))
        print(name, len(pool), pool["label"].nunique(), flush=True)


if __name__ == "__main__":
    main()
