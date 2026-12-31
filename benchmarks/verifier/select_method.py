# ruff: noqa: E501
"""Choose the Valora method on MASSIVE (protocol, section 7) and write selection.json/SELECTION.md.

    python select_method.py --raw results/raw_tuning.csv --out results
"""

import argparse
import json
from pathlib import Path

import pandas as pd

SIMPLICITY = ["label_noise", "label_noise_k5", "label_noise_k20", "difficulty",
              "blend_w25", "blend_w50", "blend_w75", "valora_full"]
TOL = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw_tuning.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    d = pd.read_csv(args.raw)
    crit = d[(d["mode"] == "neighbor") & (d.rate == 0.05)]
    per = crit.groupby(["method", "dataset"]).r10.mean().unstack()
    per["average"] = per.mean(axis=1)
    per = per.loc[SIMPLICITY].sort_values("average", ascending=False)
    best = per["average"].max()
    close = [m for m in SIMPLICITY if per.loc[m, "average"] >= best - TOL]
    selected = close[0]
    others = d.groupby(["method", "mode", "rate"]).r10.mean().unstack(["mode", "rate"]).round(3)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    (out / "selection.json").write_text(json.dumps(
        {"selected": selected, "criterion": "R@10, neighbor errors 5%, MASSIVE fr+en average",
         "best_score": round(float(best), 4), "within_tolerance": close, "tolerance": TOL},
        indent=2))
    md = [
        "# Choix de la méthode de Valora (MASSIVE, jeux de réglage)", "",
        "Règle (PROTOCOL.md, section 7) : meilleur R@10 moyen, erreurs entre classes voisines à 5 %,",
        "moyenné entre MASSIVE fr-FR et en-US, 20 tirages. Parmi les candidats à moins de 1 point du",
        "meilleur, on prend le plus simple (ordre : label_noise, difficulty, mélange, valora_full).", "",
        "| méthode | massive_fr | massive_en | moyenne |", "|---|---|---|---|",
    ]
    for m, r in per.iterrows():
        md.append(f"| `{m}` | {r['massive_fr']:.3f} | {r['massive_en']:.3f} | {r['average']:.3f} |")
    names = ", ".join(f"`{c}`" for c in close)
    md += ["", f"Candidats à moins de 1 point du meilleur ({best:.3f}) : {names}.",
           f"**Méthode retenue : `{selected}`.**", "",
           "## Autres modes et taux sur MASSIVE",
           "R@10 moyen des deux jeux, pour information ; ne sert pas au choix.", "",
           "| méthode | " + " | ".join(f"{m} {int(r * 100)} %" for m, r in others.columns)
           + " |",
           "|---|" + "---|" * len(others.columns)]
    for m, r in others.iterrows():
        md.append(f"| `{m}` | " + " | ".join(f"{v:.3f}" for v in r) + " |")
    (out / "SELECTION.md").write_text("\n".join(md) + "\n")
    print(selected, close)


if __name__ == "__main__":
    main()
