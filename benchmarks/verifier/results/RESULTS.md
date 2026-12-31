# « Vérifier » : résultats (protocole `PROTOCOL.md`)

> **Bilan : le critère fixé à l'avance n'est pas atteint. Décision du mainteneur : « Vérifier » n'est ni mis en avant ni construit. Étude conservée avec son échec.**

Tous les nombres sont en % ; « ± » est la demi-largeur de l'intervalle à 95 % (Student, 20 tirages appariés). Les erreurs sont **simulées** (voir limites). Données brutes : `raw_publication.csv`, résumés : `summary_publication.csv`, `paired_differences_publication.csv`. Méthode de Valora choisie sur MASSIVE : `blend_w75` (voir `SELECTION.md`).

## Verdict du critère fixé à l'avance

Critère : sur chaque jeu français, 5 % d'erreurs entre classes voisines, 10 % relus, la méthode retenue retrouve au moins 60 % des erreurs **et** reste à 5 points au plus sous Cleanlab.

| jeu | Valora retenue (R@10) | Cleanlab (R@10) | écart (Cleanlab − Valora) | ≥ 60 % | écart ≤ 5 pts |
|---|---|---|---|---|---|
| tweets_fr | 47.6 (IC 45.5 – 49.6) | 57.4 | +9.9 | **non** | **non** |
| alloprof_fr | 81.7 (IC 80.1 – 83.4) | 56.1 | -25.6 | oui | oui |

**Critère atteint : NON.** Le verdict n'est pas rediscuté après coup (protocole, section 8).

## R@10 : part des erreurs retrouvées en relisant 10 % des textes

### Entre classes voisines, 5 % d'erreurs (cas du critère)

| méthode | tweets_fr | alloprof_fr | clinc150 | banking77 | bitext_en |
|---|---|---|---|---|---|
| `valora_selected` | 48 ± 2 | 82 ± 2 | 99 ± 0 | 95 ± 1 | 100 ± 0 |
| `label_noise` | 43 ± 2 | 80 ± 2 | 100 ± 0 | 98 ± 1 | 100 ± 0 |
| `difficulty` | 39 ± 2 | 76 ± 2 | 96 ± 1 | 90 ± 1 | 99 ± 0 |
| `valora_full` | 49 ± 2 | 81 ± 2 | 98 ± 1 | 95 ± 1 | 99 ± 0 |
| `lr_oof` | 59 ± 2 | 23 ± 2 | 98 ± 1 | 88 ± 1 | 100 ± 0 |
| `cleanlab` | 57 ± 2 | 56 ± 3 | 98 ± 0 | 85 ± 2 | 100 ± 0 |
| `llm_local` | 29 ± 2 | 43 ± 2 | 34 ± 2 | 47 ± 2 | 51 ± 2 |
| `random` | 10 ± 2 | 11 ± 1 | 9 ± 1 | 9 ± 1 | 9 ± 1 |

### Uniformes, 5 % d'erreurs

| méthode | tweets_fr | alloprof_fr | clinc150 | banking77 | bitext_en |
|---|---|---|---|---|---|
| `valora_selected` | 45 ± 3 | 93 ± 1 | 99 ± 0 | 97 ± 1 | 100 ± 0 |
| `label_noise` | 41 ± 2 | 92 ± 1 | 100 ± 0 | 99 ± 0 | 100 ± 0 |
| `difficulty` | 37 ± 2 | 89 ± 1 | 98 ± 1 | 93 ± 1 | 100 ± 0 |
| `valora_full` | 45 ± 2 | 91 ± 1 | 99 ± 0 | 97 ± 1 | 100 ± 0 |
| `lr_oof` | 55 ± 3 | 76 ± 2 | 98 ± 0 | 93 ± 1 | 100 ± 0 |
| `cleanlab` | 53 ± 3 | 74 ± 2 | 99 ± 0 | 88 ± 1 | 100 ± 0 |
| `llm_local` | 27 ± 2 | 42 ± 2 | 36 ± 2 | 48 ± 2 | 54 ± 1 |
| `random` | 10 ± 1 | 10 ± 1 | 11 ± 1 | 11 ± 1 | 11 ± 1 |

## P@100 : précision des 100 premiers signalements (voisines, 5 %)

| méthode | tweets_fr | alloprof_fr | clinc150 | banking77 | bitext_en |
|---|---|---|---|---|---|
| `valora_selected` | 31 ± 1 | 59 ± 1 | 96 ± 1 | 89 ± 1 | 100 ± 0 |
| `label_noise` | 27 ± 1 | 54 ± 1 | 95 ± 0 | 91 ± 1 | 100 ± 0 |
| `difficulty` | 24 ± 2 | 53 ± 2 | 90 ± 1 | 79 ± 2 | 99 ± 1 |
| `valora_full` | 31 ± 1 | 54 ± 2 | 94 ± 1 | 88 ± 1 | 89 ± 1 |
| `lr_oof` | 42 ± 2 | 12 ± 1 | 98 ± 0 | 82 ± 1 | 100 ± 0 |
| `cleanlab` | 38 ± 2 | 39 ± 2 | 95 ± 1 | 70 ± 1 | 100 ± 0 |
| `llm_local` | 15 ± 1 | 21 ± 2 | 17 ± 2 | 22 ± 2 | 25 ± 2 |
| `random` | 5 ± 1 | 5 ± 1 | 4 ± 1 | 4 ± 1 | 4 ± 1 |

## R@5 : relecture de 5 % des textes (voisines, 5 %)

| méthode | tweets_fr | alloprof_fr | clinc150 | banking77 | bitext_en |
|---|---|---|---|---|---|
| `valora_selected` | 32 ± 2 | 62 ± 2 | 88 ± 1 | 79 ± 1 | 97 ± 0 |
| `label_noise` | 28 ± 2 | 58 ± 2 | 91 ± 0 | 82 ± 1 | 99 ± 0 |
| `difficulty` | 24 ± 2 | 55 ± 2 | 80 ± 1 | 69 ± 1 | 91 ± 1 |
| `valora_full` | 32 ± 1 | 57 ± 2 | 82 ± 1 | 79 ± 1 | 78 ± 1 |
| `lr_oof` | 44 ± 2 | 12 ± 1 | 89 ± 1 | 69 ± 1 | 98 ± 0 |
| `cleanlab` | 39 ± 2 | 40 ± 2 | 84 ± 2 | 61 ± 1 | 99 ± 0 |
| `llm_local` | 15 ± 1 | 20 ± 2 | 17 ± 1 | 23 ± 1 | 26 ± 1 |
| `random` | 5 ± 1 | 5 ± 1 | 4 ± 1 | 4 ± 1 | 4 ± 1 |

## Autres taux, R@10 de la méthode retenue et de Cleanlab

| jeu | mode | taux | Valora retenue | Cleanlab | hasard |
|---|---|---|---|---|---|
| tweets_fr | neighbor | 2 % | 51 ± 3 | 59 ± 4 | 11 ± 3 |
| tweets_fr | neighbor | 5 % | 48 ± 2 | 57 ± 2 | 10 ± 2 |
| tweets_fr | neighbor | 10 % | 38 ± 1 | 48 ± 2 | 10 ± 1 |
| tweets_fr | uniform | 2 % | 50 ± 4 | 59 ± 4 | 10 ± 2 |
| tweets_fr | uniform | 5 % | 45 ± 3 | 53 ± 3 | 10 ± 1 |
| tweets_fr | uniform | 10 % | 38 ± 1 | 48 ± 1 | 10 ± 1 |
| alloprof_fr | neighbor | 2 % | 90 ± 2 | 64 ± 5 | 11 ± 2 |
| alloprof_fr | neighbor | 5 % | 82 ± 2 | 56 ± 3 | 11 ± 1 |
| alloprof_fr | neighbor | 10 % | 66 ± 1 | 50 ± 2 | 10 ± 1 |
| alloprof_fr | uniform | 2 % | 97 ± 1 | 81 ± 4 | 10 ± 2 |
| alloprof_fr | uniform | 5 % | 93 ± 1 | 74 ± 2 | 10 ± 1 |
| alloprof_fr | uniform | 10 % | 79 ± 1 | 65 ± 1 | 11 ± 1 |
| clinc150 | neighbor | 2 % | 100 ± 0 | 99 ± 1 | 12 ± 1 |
| clinc150 | neighbor | 5 % | 99 ± 0 | 98 ± 0 | 9 ± 1 |
| clinc150 | neighbor | 10 % | 86 ± 1 | 89 ± 1 | 11 ± 1 |
| clinc150 | uniform | 2 % | 100 ± 0 | 99 ± 1 | 10 ± 2 |
| clinc150 | uniform | 5 % | 99 ± 0 | 99 ± 0 | 11 ± 1 |
| clinc150 | uniform | 10 % | 89 ± 1 | 88 ± 1 | 10 ± 1 |
| banking77 | neighbor | 2 % | 98 ± 1 | 91 ± 2 | 12 ± 1 |
| banking77 | neighbor | 5 % | 95 ± 1 | 85 ± 2 | 9 ± 1 |
| banking77 | neighbor | 10 % | 78 ± 1 | 72 ± 1 | 11 ± 1 |
| banking77 | uniform | 2 % | 99 ± 1 | 94 ± 2 | 10 ± 2 |
| banking77 | uniform | 5 % | 97 ± 1 | 88 ± 1 | 11 ± 1 |
| banking77 | uniform | 10 % | 83 ± 1 | 73 ± 1 | 10 ± 1 |
| bitext_en | neighbor | 2 % | 100 ± 0 | 100 ± 0 | 12 ± 1 |
| bitext_en | neighbor | 5 % | 100 ± 0 | 100 ± 0 | 9 ± 1 |
| bitext_en | neighbor | 10 % | 93 ± 0 | 100 ± 0 | 11 ± 1 |
| bitext_en | uniform | 2 % | 100 ± 0 | 100 ± 0 | 10 ± 2 |
| bitext_en | uniform | 5 % | 100 ± 0 | 100 ± 0 | 11 ± 1 |
| bitext_en | uniform | 10 % | 97 ± 0 | 100 ± 0 | 10 ± 1 |

## Différences appariées avec Cleanlab (R@10, voisines 5 %, en points)

| jeu | méthode | écart moyen vs Cleanlab | IC 95 % |
|---|---|---|---|
| tweets_fr | `valora_selected` | -9.9 | -12.7 à -7.1 |
| tweets_fr | `valora_full` | -8.3 | -11.2 à -5.4 |
| tweets_fr | `lr_oof` | +1.6 | +0.1 à +3.2 |
| alloprof_fr | `valora_selected` | +25.6 | +22.4 à +28.8 |
| alloprof_fr | `valora_full` | +24.5 | +21.6 à +27.4 |
| alloprof_fr | `lr_oof` | -33.2 | -36.1 à -30.3 |
| clinc150 | `valora_selected` | +0.4 | -0.2 à +1.0 |
| clinc150 | `valora_full` | -0.0 | -0.6 à +0.6 |
| clinc150 | `lr_oof` | -0.5 | -1.0 à -0.1 |
| banking77 | `valora_selected` | +9.7 | +8.1 à +11.3 |
| banking77 | `valora_full` | +9.5 | +8.0 à +11.0 |
| banking77 | `lr_oof` | +2.8 | +1.5 à +4.0 |
| bitext_en | `valora_selected` | -0.2 | -0.3 à -0.0 |
| bitext_en | `valora_full` | -0.6 | -0.8 à -0.3 |
| bitext_en | `lr_oof` | +0.0 | +0.0 à +0.0 |

## Contrôle exploratoire, post hoc (hors protocole, ne modifie pas le verdict)

Le protocole fixe l'entrée de Cleanlab à une régression logistique sans standardisation. Cette régression s'ajuste mal aux embeddings e5 (c'est visible sur alloprof_fr). On a refait `lr_oof` et Cleanlab avec la régression standardisée de la bibliothèque (`exploratory_cleanlab_scaled.py`), R@10, voisines 5 % :

| méthode | tweets_fr | alloprof_fr | clinc150 | banking77 | bitext_en |
|---|---|---|---|---|---|
| `valora_selected` | 48 ± 2 | 82 ± 2 | 99 ± 0 | 95 ± 1 | 100 ± 0 |
| `valora_full` | 49 ± 2 | 81 ± 2 | 98 ± 1 | 95 ± 1 | 99 ± 0 |
| `lr_oof` | 59 ± 2 | 23 ± 2 | 98 ± 1 | 88 ± 1 | 100 ± 0 |
| `lr_oof_scaled` | 39 ± 2 | 76 ± 2 | 96 ± 1 | 90 ± 1 | 99 ± 0 |
| `cleanlab` | 57 ± 2 | 56 ± 3 | 98 ± 0 | 85 ± 2 | 100 ± 0 |
| `cleanlab_scaled` | 30 ± 2 | 65 ± 2 | 94 ± 1 | 83 ± 1 | 99 ± 0 |

Lecture : la comparaison avec Cleanlab dépend beaucoup du classifieur qui lui fournit ses probabilités. Sur alloprof_fr, l'avantage de Valora diminue avec un classifieur plus fort mais reste net. Sur tweets_fr, c'est l'inverse : la régression non standardisée (plus régularisée) fait mieux que la régression standardisée.

## Limites

- **Erreurs simulées uniquement.** Aucun jeu dont les vraies erreurs sont connues n'a pu être inclus : les listes trouvées (extraits Hugging Face de candidats signalés par Cleanlab) n'ont pas de licence déclarée et ne sont pas validées par des humains ; labelerrors.com n'a pas été utilisé, sa licence n'ayant pas été vérifiée. Les vraies erreurs sont probablement moins régulières que les simulées.
- **Erreurs d'origine non comptées.** Les jeux contiennent déjà des étiquettes discutables (surtout tweets_fr, sentiment subjectif). Elles prennent des places de relecture sans compter comme erreurs retrouvées, ce qui abaisse tous les rappels de ce jeu.
- **Intervalles étroits.** Ils ne couvrent que le hasard des erreurs tirées sur un échantillon et des embeddings fixes (3 000 textes au plus par jeu, 1 839 et 1 790 pour les deux jeux français), pas la variation entre échantillons.
- **LLM local faible, à lire avec prudence.** Qwen3-4B-Instruct-2507, sans exemples, avec les noms de classes seuls ; la précision zéro-coup sur les étiquettes d'origine est : tweets_fr 62 %, alloprof_fr 76 %, clinc150 65 %, banking77 78 %, bitext_en 76 %. Les regroupements de CLINC150 et BANKING77 sont faits à la main pour le benchmark « Choisir » : le LLM ne peut pas les deviner. Un modèle plus gros ou des exemples changeraient sans doute le résultat.
- **Écart avec l'essai rapide du mainteneur (cause probable, non rejouée).** Cet essai (3 tirages) donnait sur BANKING77 et CLINC150 des rappels bien plus bas (difficulty 72 et 84 %, label_noise 59 et 61 %, Cleanlab 77 et 82 %) que ceux de ce tableau (label_noise 98 et 100 %). Le code confirme que le benchmark regroupe BANKING77 en 7 équipes et CLINC150 en 8 domaines (`benchmarks/credible/datasets.py`, `BANKING_TEAMS` et `CLINC_DOMAINS`) : avec 7 et 8 grandes classes, une erreur entre classes voisines est plus facile à voir qu'entre deux des 77 ou 150 intentions d'origine, qui sont très proches. Le script de l'essai n'est pas dans le dépôt : cette explication est une hypothèse, on ne l'a pas vérifiée en rejouant l'étude sur les classes d'origine. Les rappels de BANKING77, CLINC150 et bitext (95 à 100 %) ne sont donc pas représentatifs d'une tâche à nombreuses classes fines.
- **« Plus fiable que Cleanlab » n'est pas démontré.** L'avantage sur Cleanlab ne tient que sur un jeu, alloprof_fr, et il vient en partie d'un Cleanlab alimenté par une régression logistique mal ajustée (contrôle exploratoire ci-dessus : l'écart passe de +26 à +17 points avec une régression standardisée). Sur l'autre jeu français, tweets_fr, Valora est derrière. Sur les trois jeux anglais, il n'y a pas de différence nette.
- **Classes voisines définies par TF-IDF**, donc indépendamment des embeddings comparés, mais ce n'est qu'une des façons de simuler des confusions.
- Cleanlab 2.9.0, licence Apache-2.0 (paquet PyPI et dépôt GitHub). Utilisé seulement dans ce dossier.
- **Condition pour rouvrir le sujet.** Un client fournit de vrais textes classés par thème et accepte d'en relire un échantillon : c'est la seule façon de mesurer sur de vraies erreurs.
- Le choix de la méthode sur MASSIVE a retenu `blend_w75` à 0,5 point de `valora_full` ; les deux sont rapportées.

