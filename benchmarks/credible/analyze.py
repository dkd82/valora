"""Analyse results/*/draw*.json: paired differences, bootstrap CIs, curves, hypothesis checks.

    python analyze.py --results results --out report_out

Outputs (in --out): summary.csv, paired.csv, savings.csv, hypotheses.json, curves_<dataset>.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {
    "random": "Aléatoire",
    "uncertainty": "Incertitude (modèle cible)",
    "diversity": "Diversité seule",
    "mix_unc_div": "Mélange incertitude + diversité",
    "valora_strong": "Valora (proxy fort)",
    "valora_weak": "Valora (proxy faible)",
    "proxy_unc_strong": "Incertitude du proxy fort",
    "proxy_unc_weak": "Incertitude du proxy faible",
    "llm_0shot": "LLM classement, 0 exemple",
    "llm_5shot": "LLM classement, 5 exemples/classe",
}
B = 10_000


def load(results: Path):
    rows = {}
    for path in sorted(results.glob("*/draw*.json")):
        d = json.loads(path.read_text())
        rows.setdefault(d["dataset"], []).append(d)
    return rows


def curves_array(draws, strategy):
    return np.array([d["curves"][strategy] for d in draws if strategy in d["curves"]])


def boot_ci(values, rng, stat=np.mean):
    values = np.asarray(values)
    idx = rng.integers(0, len(values), size=(B, len(values)))
    boots = stat(values[idx], axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def labels_to_reach(n_labels, mean_curve, target):
    """Interpolated number of labels at which a mean curve first reaches ``target``."""
    for i in range(1, len(mean_curve)):
        if mean_curve[i] >= target > mean_curve[i - 1] or (i == 1 and mean_curve[0] >= target):
            if mean_curve[0] >= target:
                return float(n_labels[0])
            frac = (target - mean_curve[i - 1]) / (mean_curve[i] - mean_curve[i - 1])
            return float(n_labels[i - 1] + frac * (n_labels[i] - n_labels[i - 1]))
    return float("nan")


def pct(boots, total, q):
    if len(boots) == 0:
        return float("nan")
    return float(np.percentile(100 * (1 - boots / total), q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report_out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(0)
    data = load(Path(args.results))
    summary, paired, savings = [], [], []
    per_ds_auc = {}
    for name, draws in data.items():
        n_labels = np.array(draws[0]["n_labels"])
        strategies = [s for s in NAMES if s in draws[0]["curves"]]
        auc = {s: curves_array(draws, s).mean(axis=1) for s in strategies}
        final = {s: curves_array(draws, s)[:, -1] for s in strategies}
        per_ds_auc[name] = auc
        for s in strategies:
            lo, hi = boot_ci(auc[s], rng)
            flo, fhi = boot_ci(final[s], rng)
            summary.append(dict(dataset=name, strategy=s, draws=len(auc[s]),
                                auc=auc[s].mean(), auc_lo=lo, auc_hi=hi,
                                final=final[s].mean(), final_lo=flo, final_hi=fhi))
        for ref in ("random", "uncertainty", "diversity", "mix_unc_div"):
            for s in strategies:
                if s == ref:
                    continue
                d = auc[s] - auc[ref]
                lo, hi = boot_ci(d, rng)
                paired.append(dict(dataset=name, strategy=s, versus=ref, auc_diff=d.mean(),
                                   lo=lo, hi=hi, wins=int((d > 0).sum()), draws=len(d)))
        # Label savings: labels needed to match the final F1 of random (mean curve).
        mean_random = curves_array(draws, "random").mean(axis=0)
        target = mean_random[-1]
        for s in strategies:
            mc = curves_array(draws, s).mean(axis=0)
            need = labels_to_reach(n_labels, mc, target)
            boots = []
            arr = curves_array(draws, s)
            rnd = curves_array(draws, "random")
            for _ in range(2000):
                idx = rng.integers(0, len(arr), size=len(arr))
                t = rnd[idx].mean(axis=0)[-1]
                boots.append(labels_to_reach(n_labels, arr[idx].mean(axis=0), t))
            boots = np.array(boots)
            ok = ~np.isnan(boots)
            savings.append(dict(
                dataset=name, strategy=s, labels_random=float(n_labels[-1]), labels_needed=need,
                saving_pct=100 * (1 - need / n_labels[-1]) if not np.isnan(need) else np.nan,
                reach_share=float(ok.mean()),
                saving_lo=pct(boots[ok], n_labels[-1], 2.5),
                saving_hi=pct(boots[ok], n_labels[-1], 97.5),
            ))
        plot(name, draws, strategies, n_labels, out)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(savings).to_csv(out / "savings.csv", index=False)
    hyp = hypotheses(per_ds_auc, rng)
    (out / "hypotheses.json").write_text(json.dumps(hyp, indent=2))
    print(json.dumps(hyp, indent=2))


def hypotheses(per_ds_auc, rng):
    res = {"H1": {}, "H2": {}, "H3": {}}
    for name, auc in per_ds_auc.items():
        d1 = auc["valora_strong"] - auc["random"]
        lo, hi = boot_ci(d1, rng)
        res["H1"][name] = dict(diff=float(d1.mean()), lo=lo, hi=hi, supported=lo > 0)
        if all(k in auc for k in ("proxy_unc_strong", "proxy_unc_weak", "valora_weak")):
            drop_v = auc["valora_strong"] - auc["valora_weak"]
            drop_u = auc["proxy_unc_strong"] - auc["proxy_unc_weak"]
            d2 = drop_u - drop_v  # > 0: Valora loses less when the proxy is weak
            lo, hi = boot_ci(d2, rng)
            res["H2"][name] = dict(valora_drop=float(drop_v.mean()), unc_drop=float(drop_u.mean()),
                                   diff=float(d2.mean()), lo=lo, hi=hi, supported=lo > 0)
        d3 = auc["valora_strong"] - auc["uncertainty"]
        lo, hi = boot_ci(d3, rng)
        res["H3"][name] = dict(diff=float(d3.mean()), lo=lo, hi=hi,
                               refuted=hi < 0, supported=lo >= 0 or hi >= 0 and lo > -0.002)
    for h in res:
        flags = [v["supported"] for v in res[h].values()]
        res[h]["_datasets_supporting"] = f"{sum(flags)}/{len(flags)}"
    return res


def plot(name, draws, strategies, n_labels, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"random": "#888", "uncertainty": "#d97706", "diversity": "#7c3aed",
              "mix_unc_div": "#db2777", "valora_strong": "#0f6b4a", "valora_weak": "#74c69d",
              "proxy_unc_strong": "#2563eb", "proxy_unc_weak": "#93c5fd",
              "llm_0shot": "#6b7280", "llm_5shot": "#111"}
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for s in strategies:
        arr = curves_array(draws, s)
        m = arr.mean(axis=0)
        lo = np.array([boot_ci(arr[:, j], rng)[0] for j in range(arr.shape[1])])
        hi = np.array([boot_ci(arr[:, j], rng)[1] for j in range(arr.shape[1])])
        style = "--" if s.endswith("weak") or s.startswith("llm") else "-"
        ax.plot(n_labels, m, style, color=colors[s], label=NAMES[s],
                lw=2.4 if s.startswith("valora_strong") else 1.5)
        ax.fill_between(n_labels, lo, hi, color=colors[s], alpha=0.10)
    ax.set_xlabel("Nombre d'exemples annotés (graine comprise)")
    ax.set_ylabel("Macro-F1 sur le test isolé")
    ax.set_title(f"{name} : {len(draws)} tirages appariés, IC bootstrap 95 %")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"curves_{name}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
