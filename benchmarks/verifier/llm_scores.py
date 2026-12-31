"""Zero-shot class probabilities from a local open LLM (protocol, method 6).

    python llm_scores.py --root data

For each text, the model sees the text and a lettered list of the classes of the dataset and
answers with one letter. The distribution over the letters (softmax of the next-token logits
restricted to the class letters) is stored once per text: it does not depend on any label.
Class names below were fixed before any result (dataset cards / label sets).
"""

from __future__ import annotations

import argparse
import string
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # Apache-2.0

TASKS = {
    "tweets_fr": ("the sentiment expressed by a French tweet",
                  {"0": "negative", "1": "neutral", "2": "positive"}),
    "alloprof_fr": ("the school subject of a page title from a French-language homework help site",
                    {"french": "French language", "math": "mathematics", "history": "history",
                     "science": "science", "english": "English language", "physics": "physics",
                     "contemporary_world": "contemporary world", "geography": "geography",
                     "chemistry": "chemistry", "financial_ed": "financial education",
                     "tips": "study tips", "revision": "exam revision",
                     "native_communities": "native communities"}),
    "clinc150": ("the domain of a request to a voice assistant", None),
    "banking77": ("the customer-service team a banking customer message should be routed to", None),
    "bitext_en": ("the category of a customer-support request", None),
}


def build_prompt(tok, task, text, letters, names):
    options = "\n".join(f"{letters[i]}. {n}" for i, n in enumerate(names))
    user = (f"Classify {task}.\n\nText: {text}\n\nOptions:\n{options}\n\n"
            "Answer with the letter of the correct option only.")
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    root = Path(args.root)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    for name, (task, mapping) in TASKS.items():
        out = root / f"llm_{name}.npz"
        if out.exists():
            continue
        pool = pd.read_parquet(root / f"{name}_pool.parquet")
        classes = sorted(pool["label"].astype(str).unique())
        names = [(mapping or {}).get(c, c.replace("_", " ")) for c in classes]
        letters = string.ascii_uppercase[: len(classes)]
        ids = [tok.encode(L, add_special_tokens=False)[0] for L in letters]
        prompts = [build_prompt(tok, task, t, letters, names) for t in pool["text"]]
        probs = []
        for i in range(0, len(prompts), args.batch):
            enc = tok(prompts[i:i + args.batch], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                logits = model(**enc).logits[:, -1, :][:, ids].float()
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        P = np.vstack(probs)
        np.savez(out, probs=P, classes=np.array(classes))
        acc = float((np.array(classes)[P.argmax(1)] == pool["label"].astype(str).to_numpy()).mean())
        print(name, P.shape, "zero-shot accuracy on original labels:", round(acc, 3), flush=True)


if __name__ == "__main__":
    main()
