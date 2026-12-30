"""Embed pool texts with multilingual-e5-small (cost/quality comparison for the platform).

    python embed_small.py --root data
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from valora import SentenceTransformerEmbedder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root = Path(args.root)
    emb = SentenceTransformerEmbedder("intfloat/multilingual-e5-small", device=args.device)
    for pool in sorted(root.glob("*_pool.parquet")):
        name = pool.name[: -len("_pool.parquet")]
        out = root / f"emb_{name}_pool_e5small.npy"
        if not out.exists():
            texts = pd.read_parquet(pool)["text"].tolist()
            np.save(out, emb.embed_normed(texts).astype(np.float32))
            print(name, len(texts))


if __name__ == "__main__":
    main()
