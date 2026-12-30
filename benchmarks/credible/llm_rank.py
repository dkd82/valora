"""Direct ranking by a local open LLM: "how useful is this text to annotate?".

For every pool text, the LLM sees the class list (and, in the 5-shot setting, 5 labeled examples
per class) and rates the text from 0 (useless to annotate) to 9 (very informative: ambiguous,
atypical or on a class boundary). The score is the expected digit under the model's next-token
distribution, so it is deterministic and needs one forward pass per text.

The ranking is computed once per dataset (static). The 5 examples per class of the 5-shot prompt
are NOT counted in the annotation budget: this favours the LLM.

    python llm_rank.py --root data --out llm_scores
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datasets as ds  # noqa: E402

MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # Apache-2.0
LABEL_NAMES = {"tweets_fr": {"0": "negative", "1": "neutral", "2": "positive"}}
TASKS = {
    "clinc150": "assistant requests, routed to a domain",
    "banking77": "customer messages to a bank, routed to a team",
    "tweets_fr": "French tweets, labelled by sentiment",
    "alloprof_fr": "French school-help questions, labelled by school subject",
    "bitext_en": "customer-support requests, routed to a category",
}


def build_prefix(name, labels, pool, shots, seed=12345):
    names = LABEL_NAMES.get(name, {})
    classes = sorted(set(labels))
    lines = [
        f"You help build a training set for a text classifier. Texts are {TASKS[name]}.",
        "Classes: " + ", ".join(names.get(c, c) for c in classes) + ".",
    ]
    if shots:
        rng = np.random.default_rng(seed)
        lines.append("Labeled examples:")
        for c in classes:
            idx = np.flatnonzero(np.asarray(labels) == c)
            for i in rng.choice(idx, size=min(shots, len(idx)), replace=False):
                lines.append(f'- "{pool[i][:200]}" -> {names.get(c, c)}')
    lines.append(
        "Rate how useful the following text would be to annotate for training the classifier: "
        "0 = useless (obvious, redundant), 9 = very useful (ambiguous, atypical, near a class "
        "boundary). Answer with a single digit."
    )
    return "\n".join(lines)


@torch.no_grad()
def score(model, tok, prefix, texts, batch_size):
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    out = np.zeros(len(texts), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])
    for start in range(0, len(texts), batch_size):
        idx = order[start : start + batch_size]
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": f'{prefix}\n\nText: "{texts[i][:400]}"'}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for i in idx
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
        probs = torch.softmax(logits[:, digit_ids].float(), dim=-1)
        out[idx] = (probs * torch.arange(10, device=probs.device)).sum(dim=-1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="llm_scores")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    for name in ds.NAMES:
        if args.only and args.only != name:
            continue
        pool = pd.read_parquet(root / f"{name}_pool.parquet")
        texts, labels = pool["text"].tolist(), pool["label"].tolist()
        for shots in (0, 5):
            path = out / f"{name}__shots{shots}.npy"
            if path.exists():
                continue
            t0 = time.time()
            prefix = build_prefix(name, labels, texts, shots)
            s = score(model, tok, prefix, texts, args.batch_size)
            np.save(path, s)
            print(f"{name} shots={shots} n={len(texts)} {time.time() - t0:.0f}s "
                  f"mean={s.mean():.2f} std={s.std():.2f}", flush=True)


if __name__ == "__main__":
    main()
