# ruff: noqa: E501
"""Aggregate raw publication results into summary tables and the verdict (protocol, sections 6 and 8).

    python analyze.py --raw results/raw_publication.csv --out results
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FRENCH = ["tweets_fr", "alloprof_fr"]
ORDER = ["valora_selected", "label_noise", "difficulty", "valora_full", "lr_oof", "cleanlab",
         "llm_local", "random"]


def ci(x):
    x = np.asarray(x, dtype=float)
    m = x.mean()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return m, m - h, m + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw_publication.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--selection", default="results/selection.json")
    args = ap.parse_args()
    d = pd.read_csv(args.raw)
    sel = json.loads(Path(args.selection).read_text())["selected"]
    out = Path(args.out)

    rows = []
    for (ds, mode, rate, method), g in d.groupby(["dataset", "mode", "rate", "method"]):
        g = g.sort_values("draw")
        row = dict(dataset=ds, mode=mode, rate=rate, method=method, draws=len(g))
        for m in ("r5", "r10", "p100"):
            mean, lo, hi = ci(g[m])
            row.update({f"{m}": mean, f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary_publication.csv", index=False)

    # paired differences of r10 vs cleanlab and vs random
    diffs = []
    piv = d.pivot_table(index=["dataset", "mode", "rate", "draw"], columns="method", values="r10")
    for (ds, mode, rate), g in piv.groupby(level=[0, 1, 2]):
        for m in [c for c in ORDER if c in g.columns and c != "cleanlab"]:
            for ref in ("cleanlab", "random"):
                if m == ref or ref not in g.columns:
                    continue
                mean, lo, hi = ci((g[m] - g[ref]).to_numpy())
                diffs.append(dict(dataset=ds, mode=mode, rate=rate, method=m, vs=ref,
                                  diff_r10=mean, lo=lo, hi=hi))
    pd.DataFrame(diffs).to_csv(out / "paired_differences_publication.csv", index=False)

    # verdict (protocol section 8)
    verdict, lines = True, []
    for ds in FRENCH:
        g = summ[(summ.dataset == ds) & (summ["mode"] == "neighbor") & (summ.rate == 0.05)].set_index("method")
        v, c = g.loc["valora_selected"], g.loc["cleanlab"]
        ok1, ok2 = v.r10 >= 0.60, (c.r10 - v.r10) <= 0.05
        verdict &= bool(ok1 and ok2)
        lines.append(dict(dataset=ds, valora_r10=v.r10, valora_lo=v.r10_lo, valora_hi=v.r10_hi,
                          cleanlab_r10=c.r10, gap_vs_cleanlab=c.r10 - v.r10,
                          cond_recall_ge_60=bool(ok1), cond_gap_le_5=bool(ok2)))
    res = {"selected_method": sel, "criterion_met": bool(verdict), "french_datasets": lines}
    (out / "verdict.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
