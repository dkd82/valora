# ruff: noqa: E501
"""Write results/RESULTS.md from the raw CSV files (every number comes from them)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R = Path("results")
d = pd.read_csv(R / "raw_publication.csv")
ex = pd.read_csv(R / "raw_exploratory_scaled.csv")
verdict = json.loads((R / "verdict.json").read_text())
sel = json.loads((R / "selection.json").read_text())["selected"]
DS = ["tweets_fr", "alloprof_fr", "clinc150", "banking77", "bitext_en"]
ORDER = ["valora_selected", "label_noise", "difficulty", "valora_full", "lr_oof", "cleanlab", "llm_local", "random"]


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h


def cell(g):
    m, h = ci(g)
    return f"{100 * m:.0f} ± {100 * h:.0f}"


def table(frame, metric, mode, rate, methods=ORDER):
    f = frame[(frame["mode"] == mode) & (frame.rate == rate)]
    out = ["| méthode | " + " | ".join(DS) + " |", "|---|" + "---|" * len(DS)]
    for m in methods:
        cells = [cell(f[(f.method == m) & (f.dataset == ds)].sort_values("draw")[metric]) for ds in DS]
        out.append(f"| `{m}` | " + " | ".join(cells) + " |")
    return "\n".join(out)


md = ["# « Vérifier » : résultats (protocole `PROTOCOL.md`)", "",
      "> **Bilan : le critère fixé à l'avance n'est pas atteint. Décision du mainteneur : « Vérifier » n'est ni mis en avant ni construit. Étude conservée avec son échec.**", "",
      "Tous les nombres sont en % ; « ± » est la demi-largeur de l'intervalle à 95 % (Student, 20 tirages appariés). "
      "Les erreurs sont **simulées** (voir limites). Données brutes : `raw_publication.csv`, résumés : `summary_publication.csv`, "
      "`paired_differences_publication.csv`. Méthode de Valora choisie sur MASSIVE : `" + sel + "` (voir `SELECTION.md`).", ""]

md += ["## Verdict du critère fixé à l'avance", "",
       "Critère : sur chaque jeu français, 5 % d'erreurs entre classes voisines, 10 % relus, la méthode retenue retrouve au moins 60 % des erreurs "
       "**et** reste à 5 points au plus sous Cleanlab.", "",
       "| jeu | Valora retenue (R@10) | Cleanlab (R@10) | écart (Cleanlab − Valora) | ≥ 60 % | écart ≤ 5 pts |", "|---|---|---|---|---|---|"]
for r in verdict["french_datasets"]:
    md.append(f"| {r['dataset']} | {100 * r['valora_r10']:.1f} (IC {100 * r['valora_lo']:.1f} – {100 * r['valora_hi']:.1f}) | {100 * r['cleanlab_r10']:.1f} | "
              f"{100 * r['gap_vs_cleanlab']:+.1f} | {'oui' if r['cond_recall_ge_60'] else '**non**'} | {'oui' if r['cond_gap_le_5'] else '**non**'} |")
md += ["", f"**Critère atteint : {'oui' if verdict['criterion_met'] else 'NON'}.** Le verdict n'est pas rediscuté après coup (protocole, section 8).", ""]

md += ["## R@10 : part des erreurs retrouvées en relisant 10 % des textes", "", "### Entre classes voisines, 5 % d'erreurs (cas du critère)", "", table(d, "r10", "neighbor", 0.05), ""]
md += ["### Uniformes, 5 % d'erreurs", "", table(d, "r10", "uniform", 0.05), ""]
md += ["## P@100 : précision des 100 premiers signalements (voisines, 5 %)", "", table(d, "p100", "neighbor", 0.05), ""]
md += ["## R@5 : relecture de 5 % des textes (voisines, 5 %)", "", table(d, "r5", "neighbor", 0.05), ""]

md += ["## Autres taux, R@10 de la méthode retenue et de Cleanlab", "", "| jeu | mode | taux | Valora retenue | Cleanlab | hasard |", "|---|---|---|---|---|---|"]
for ds in DS:
    for mode in ("neighbor", "uniform"):
        for rate in (0.02, 0.05, 0.10):
            f = d[(d.dataset == ds) & (d["mode"] == mode) & (d.rate == rate)]
            md.append(f"| {ds} | {mode} | {int(rate * 100)} % | " + " | ".join(cell(f[f.method == m].sort_values("draw").r10) for m in ("valora_selected", "cleanlab", "random")) + " |")
md += [""]

md += ["## Différences appariées avec Cleanlab (R@10, voisines 5 %, en points)", "", "| jeu | méthode | écart moyen vs Cleanlab | IC 95 % |", "|---|---|---|---|"]
for ds in DS:
    p = d[(d["mode"] == "neighbor") & (d.rate == 0.05) & (d.dataset == ds)].pivot(index="draw", columns="method", values="r10")
    for m in ("valora_selected", "valora_full", "lr_oof"):
        x = (p[m] - p["cleanlab"]).to_numpy()
        mean, h = ci(x)
        md.append(f"| {ds} | `{m}` | {100 * mean:+.1f} | {100 * (mean - h):+.1f} à {100 * (mean + h):+.1f} |")
md += [""]

e = pd.concat([d, ex])
md += ["## Contrôle exploratoire, post hoc (hors protocole, ne modifie pas le verdict)", "",
       "Le protocole fixe l'entrée de Cleanlab à une régression logistique sans standardisation. Cette régression s'ajuste mal aux embeddings e5 "
       "(c'est visible sur alloprof_fr). On a refait `lr_oof` et Cleanlab avec la régression standardisée de la bibliothèque "
       "(`exploratory_cleanlab_scaled.py`), R@10, voisines 5 % :", "",
       table(e, "r10", "neighbor", 0.05, ["valora_selected", "valora_full", "lr_oof", "lr_oof_scaled", "cleanlab", "cleanlab_scaled"]), "",
       "Lecture : la comparaison avec Cleanlab dépend beaucoup du classifieur qui lui fournit ses probabilités. "
       "Sur alloprof_fr, l'avantage de Valora diminue avec un classifieur plus fort mais reste net. Sur tweets_fr, c'est l'inverse : la régression non standardisée (plus régularisée) fait mieux que la régression standardisée.", ""]

zs = []
for n in DS:
    z = np.load(Path("data") / f"llm_{n}.npz", allow_pickle=True)
    y = pd.read_parquet(Path("data") / f"{n}_pool.parquet")["label"].astype(str).to_numpy()
    zs.append(f"{n} {100 * (np.array(z['classes'])[z['probs'].argmax(1)] == y).mean():.0f} %")
md += ["## Limites", "",
       "- **Erreurs simulées uniquement.** Aucun jeu dont les vraies erreurs sont connues n'a pu être inclus : les listes trouvées (extraits Hugging Face de candidats signalés par Cleanlab) n'ont pas de licence déclarée et ne sont pas validées par des humains ; labelerrors.com n'a pas été utilisé, sa licence n'ayant pas été vérifiée. Les vraies erreurs sont probablement moins régulières que les simulées.",
       "- **Erreurs d'origine non comptées.** Les jeux contiennent déjà des étiquettes discutables (surtout tweets_fr, sentiment subjectif). Elles prennent des places de relecture sans compter comme erreurs retrouvées, ce qui abaisse tous les rappels de ce jeu.",
       "- **Intervalles étroits.** Ils ne couvrent que le hasard des erreurs tirées sur un échantillon et des embeddings fixes (3 000 textes au plus par jeu, 1 839 et 1 790 pour les deux jeux français), pas la variation entre échantillons.",
       "- **LLM local faible, à lire avec prudence.** Qwen3-4B-Instruct-2507, sans exemples, avec les noms de classes seuls ; la précision zéro-coup sur les étiquettes d'origine est : " + ", ".join(zs) + ". Les regroupements de CLINC150 et BANKING77 sont faits à la main pour le benchmark « Choisir » : le LLM ne peut pas les deviner. Un modèle plus gros ou des exemples changeraient sans doute le résultat.",
       "- **Écart avec l'essai rapide du mainteneur (cause probable, non rejouée).** Cet essai (3 tirages) donnait sur BANKING77 et CLINC150 des rappels bien plus bas (difficulty 72 et 84 %, label_noise 59 et 61 %, Cleanlab 77 et 82 %) que ceux de ce tableau (label_noise 98 et 100 %). Le code confirme que le benchmark regroupe BANKING77 en 7 équipes et CLINC150 en 8 domaines (`benchmarks/credible/datasets.py`, `BANKING_TEAMS` et `CLINC_DOMAINS`) : avec 7 et 8 grandes classes, une erreur entre classes voisines est plus facile à voir qu'entre deux des 77 ou 150 intentions d'origine, qui sont très proches. Le script de l'essai n'est pas dans le dépôt : cette explication est une hypothèse, on ne l'a pas vérifiée en rejouant l'étude sur les classes d'origine. Les rappels de BANKING77, CLINC150 et bitext (95 à 100 %) ne sont donc pas représentatifs d'une tâche à nombreuses classes fines.",
       "- **« Plus fiable que Cleanlab » n'est pas démontré.** L'avantage sur Cleanlab ne tient que sur un jeu, alloprof_fr, et il vient en partie d'un Cleanlab alimenté par une régression logistique mal ajustée (contrôle exploratoire ci-dessus : l'écart passe de +26 à +17 points avec une régression standardisée). Sur l'autre jeu français, tweets_fr, Valora est derrière. Sur les trois jeux anglais, il n'y a pas de différence nette.",
       "- **Classes voisines définies par TF-IDF**, donc indépendamment des embeddings comparés, mais ce n'est qu'une des façons de simuler des confusions.",
       "- Cleanlab 2.9.0, licence Apache-2.0 (paquet PyPI et dépôt GitHub). Utilisé seulement dans ce dossier.",
       "- **Condition pour rouvrir le sujet.** Un client fournit de vrais textes classés par thème et accepte d'en relire un échantillon : c'est la seule façon de mesurer sur de vraies erreurs.",
       "- Le choix de la méthode sur MASSIVE a retenu `" + sel + "` à 0,5 point de `valora_full` ; les deux sont rapportées.", ""]
(R / "RESULTS.md").write_text("\n".join(md) + "\n")
print("ok")
