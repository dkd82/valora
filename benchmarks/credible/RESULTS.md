# Benchmark crédible : résultats (étape 3)

Protocole : [PROTOCOL.md](PROTOCOL.md), commité **avant** les résultats. Données brutes :
`results/` (un fichier par jeu et par tirage), classements du LLM : `llm_scores/`, tables et
courbes : `report/`. Tout se rejoue avec `prepare.py`, `llm_rank.py`, `run_benchmark.py`, `analyze.py`.

**Ce qui est mesuré.** 20 tirages appariés (même graine de 2 exemples par classe pour toutes les
méthodes), 9 tours de 50 exemples (de ~20 à ~470 étiquettes selon le jeu), macro-F1 d'un modèle
TF-IDF + régression logistique sur un test isolé. Les intervalles sont des IC bootstrap à 95 %
sur les 20 tirages (ils décrivent le hasard des tirages, **pas** la variabilité entre jeux de
données ni entre modèles cibles). L'AUC est le macro-F1 moyen sur la courbe : elle résume
« à budget égal, quel niveau en moyenne », en pondérant autant les petits que les grands budgets.

## Jeux (aucun n'a servi à régler Valora)

| Jeu | Langue | Licence | Pool / test | Classes | Déséquilibre | Doublons exacts | Quasi-doublons lexicaux |
|---|---|---|---|---|---|---|---|
| CLINC150 (8 domaines) | en | CC BY 3.0 | 3000 / 2000 | 8 | 1,1 | 0 % | 15 % |
| BANKING77 (7 équipes) | en | CC BY 4.0 | 3000 / 2000 | 7 | 5,4 | 0 % | 13 % |
| Tweets français | fr | CC BY 3.0 | 1839 / 870 | 3 | 1,0 | 0 % | 13 % |
| AlloProf (13 matières) | fr | MIT | 1790 / 766 | 13 | 135,7 (classe la plus rare : 3 exemples) | 0,3 % | 9 % |
| Support client Bitext | en | CDLA-Sharing-1.0 | 3000 / 2000 | 11 | 5,8 | 1,5 % (3,9 % du test aussi dans le pool) | 37 % |

Quasi-doublon : similarité TF-IDF cosinus ≥ 0,8 avec un autre texte du pool. Les regroupements de
classes de CLINC150 et BANKING77 sont faits par l'auteur. Les libellés 0/1/2 des tweets sont lus
comme négatif/neutre/positif (hypothèse non revérifiée, utilisée seulement dans l'instruction du LLM).

## AUC (macro-F1 moyen sur la courbe), moyenne [IC 95 %]

| Méthode | clinc150 | banking77 | tweets_fr | alloprof_fr | bitext_en |
|---|---|---|---|---|---|
| Aléatoire | 0.655 [0.649–0.662] | 0.680 [0.674–0.687] | 0.431 [0.423–0.439] | 0.391 [0.382–0.400] | 0.881 [0.877–0.885] |
| Incertitude (modèle cible) | 0.620 [0.607–0.632] | 0.665 [0.656–0.674] | 0.425 [0.416–0.433] | 0.374 [0.365–0.383] | 0.873 [0.866–0.879] |
| Diversité seule | 0.710 [0.708–0.712] | 0.736 [0.733–0.738] | 0.428 [0.426–0.431] | 0.412 [0.406–0.418] | 0.908 [0.905–0.910] |
| Mélange incertitude + diversité | 0.728 [0.724–0.732] | 0.733 [0.728–0.737] | 0.432 [0.426–0.438] | 0.417 [0.410–0.424] | 0.915 [0.913–0.918] |
| Valora (proxy fort) | 0.716 [0.714–0.719] | 0.741 [0.738–0.744] | 0.425 [0.421–0.429] | 0.423 [0.417–0.429] | 0.911 [0.910–0.913] |
| Valora (proxy faible) | 0.701 [0.699–0.703] | 0.706 [0.702–0.710] | 0.420 [0.415–0.424] | 0.398 [0.392–0.405] | 0.901 [0.899–0.903] |
| Incertitude du proxy fort | 0.599 [0.593–0.605] | 0.634 [0.626–0.641] | 0.406 [0.401–0.413] | 0.382 [0.372–0.392] | 0.838 [0.829–0.845] |
| Incertitude du proxy faible | 0.660 [0.655–0.665] | 0.693 [0.688–0.699] | 0.419 [0.413–0.425] | 0.393 [0.379–0.406] | 0.887 [0.881–0.892] |
| LLM classement, 0 exemple | 0.344 [0.340–0.348] | 0.526 [0.519–0.533] | 0.240 [0.238–0.242] | 0.300 [0.288–0.312] | 0.695 [0.689–0.701] |
| LLM classement, 5 exemples/classe | 0.445 [0.439–0.451] | 0.567 [0.562–0.572] | 0.325 [0.323–0.327] | 0.330 [0.324–0.336] | 0.780 [0.775–0.785] |

## Macro-F1 final (≈ 450 étiquettes)

| Méthode | clinc150 | banking77 | tweets_fr | alloprof_fr | bitext_en |
|---|---|---|---|---|---|
| Aléatoire | 0.797 [0.791–0.803] | 0.808 [0.803–0.812] | 0.488 [0.480–0.496] | 0.483 [0.472–0.493] | 0.970 [0.968–0.972] |
| Incertitude (modèle cible) | 0.823 [0.815–0.830] | 0.834 [0.830–0.838] | 0.494 [0.485–0.504] | 0.485 [0.471–0.499] | 0.989 [0.988–0.991] |
| Diversité seule | 0.830 [0.828–0.832] | 0.836 [0.835–0.838] | 0.475 [0.470–0.479] | 0.524 [0.517–0.530] | 0.981 [0.980–0.981] |
| Mélange incertitude + diversité | 0.878 [0.876–0.881] | 0.855 [0.852–0.858] | 0.485 [0.480–0.491] | 0.535 [0.527–0.544] | 0.989 [0.988–0.990] |
| Valora (proxy fort) | 0.833 [0.831–0.836] | 0.847 [0.845–0.850] | 0.484 [0.476–0.492] | 0.533 [0.528–0.538] | 0.982 [0.981–0.983] |
| Valora (proxy faible) | 0.837 [0.834–0.840] | 0.828 [0.825–0.831] | 0.476 [0.468–0.482] | 0.515 [0.508–0.522] | 0.981 [0.980–0.982] |
| Incertitude du proxy fort | 0.752 [0.746–0.758] | 0.781 [0.775–0.786] | 0.466 [0.458–0.475] | 0.491 [0.480–0.502] | 0.974 [0.972–0.976] |
| Incertitude du proxy faible | 0.829 [0.824–0.834] | 0.829 [0.824–0.833] | 0.482 [0.475–0.489] | 0.497 [0.482–0.512] | 0.986 [0.985–0.988] |
| LLM classement, 0 exemple | 0.402 [0.399–0.405] | 0.650 [0.644–0.657] | 0.281 [0.279–0.283] | 0.399 [0.387–0.411] | 0.809 [0.802–0.815] |
| LLM classement, 5 exemples/classe | 0.525 [0.521–0.529] | 0.725 [0.724–0.727] | 0.380 [0.378–0.382] | 0.394 [0.390–0.398] | 0.843 [0.837–0.850] |

## Différences appariées (gras = IC à 95 % qui exclut 0), et nombre de tirages gagnés sur 20

| Comparaison (AUC, différence appariée) | clinc150 | banking77 | tweets_fr | alloprof_fr | bitext_en |
|---|---|---|---|---|---|
| Valora (proxy fort) − Aléatoire | **+0.061** [+0.056, +0.066] 20/20 | **+0.061** [+0.054, +0.067] 20/20 | -0.006 [-0.015, +0.003] 7/20 | **+0.031** [+0.023, +0.040] 20/20 | **+0.031** [+0.027, +0.034] 20/20 |
| Valora (proxy fort) − Incertitude (modèle cible) | **+0.096** [+0.085, +0.109] 20/20 | **+0.076** [+0.067, +0.085] 20/20 | +0.000 [-0.008, +0.008] 12/20 | **+0.049** [+0.038, +0.059] 19/20 | **+0.039** [+0.033, +0.045] 20/20 |
| Valora (proxy fort) − Diversité seule | **+0.006** [+0.004, +0.009] 18/20 | **+0.005** [+0.002, +0.008] 16/20 | -0.003 [-0.007, +0.001] 4/20 | **+0.011** [+0.007, +0.015] 19/20 | **+0.004** [+0.003, +0.005] 18/20 |
| Valora (proxy fort) − Mélange incertitude + diversité | **-0.011** [-0.015, -0.007] 3/20 | **+0.008** [+0.004, +0.013] 15/20 | **-0.007** [-0.013, -0.001] 7/20 | **+0.006** [+0.000, +0.011] 14/20 | **-0.004** [-0.005, -0.002] 3/20 |
| Valora (proxy faible) − Aléatoire | **+0.046** [+0.040, +0.053] 20/20 | **+0.026** [+0.019, +0.032] 19/20 | **-0.011** [-0.020, -0.002] 7/20 | **+0.007** [+0.001, +0.013] 13/20 | **+0.020** [+0.017, +0.023] 20/20 |
| Valora (proxy faible) − Diversité seule | **-0.009** [-0.012, -0.006] 2/20 | **-0.030** [-0.033, -0.027] 0/20 | **-0.009** [-0.013, -0.004] 5/20 | **-0.013** [-0.018, -0.009] 1/20 | **-0.007** [-0.009, -0.005] 0/20 |

Courbes d'apprentissage complètes : `report/curves_<jeu>.png`. Économies d'étiquettes (nombre
d'étiquettes pour égaler le F1 final de l'aléatoire) : `report/savings.csv`.

## Verdict sur les hypothèses

- **H1 (Valora > aléatoire) : confirmée sur 4 jeux sur 5.** Gains d'AUC de +0,03 à +0,06, 20/20
  tirages gagnés sur CLINC150, BANKING77, AlloProf, Bitext. **Pas de gain sur les tweets
  français** (−0,006, IC [−0,015 ; +0,003]) : sur ce jeu, aucune méthode ne bat l'aléatoire.
- **H3 (Valora ≥ incertitude) : confirmée sur 4 jeux sur 5**, nettement (+0,04 à +0,10 d'AUC) ;
  égalité sur les tweets. Contrairement à l'ancien benchmark public (où l'incertitude gagnait),
  l'incertitude du modèle cible est ici **moins bonne que l'aléatoire en AUC sur les 5 jeux** (de −0,006 à −0,035) : départ à 2 exemples par classe, le cas où l'incertitude échoue (démarrage à froid). Ce résultat ne dit rien du régime à plus gros budget.
- **H2 (Valora plus robuste à un mauvais proxy) : réfutée.** Avec le proxy faible (hachage lexical
  + k-NN), Valora perd entre 0,005 et 0,035 d'AUC par rapport au proxy fort, sur les 5 jeux, alors que l'incertitude du proxy
  ne perd rien (elle gagne même, parce que son proxy « fort » linéaire sur embeddings est un
  mauvais sélecteur par incertitude). La comparaison est donc défavorable à l'hypothèse sur les
  5 jeux, IC exclus. Précision (étape 6) : le « proxy faible » change à la fois l'embedding (hachage) et le proxy (k-NN) ; à embedding égal (hachage), Valora fait mieux que la diversité seule (+0,001 à +0,009), donc la perte vient surtout de l'embedding.
  Ce qui reste vrai : le proxy faible reste au-dessus de l'aléatoire sur 4 jeux sur 5 (grâce au terme de couverture).

## Ce qui bat quoi, sans enjoliver

1. **La diversité seule fait presque tout le travail.** Valora (proxy fort) ne la dépasse que de
   +0,004 à +0,011 d'AUC (significatif sur 4 jeux, mais petit), et ne la dépasse pas sur les tweets.
2. **Un mélange simple « incertitude puis diversité » égale ou bat Valora sur 3 jeux sur 5**
   (CLINC150 −0,011 pour Valora, Bitext −0,004, tweets −0,007) ; Valora ne gagne que sur
   BANKING77 (+0,008) et, à peine, sur AlloProf (+0,006, IC touchant 0).
   Le mélange n'a aucun proxy à régler et ne demande qu'un modèle cible.
3. **Le classement direct par un LLM local (Qwen3-4B) est le pire** : nettement sous l'aléatoire
   sur les 5 jeux, même avec 5 exemples par classe donnés gratuitement. Réserve : classement
   statique, sans diversité, donc il propose des textes très similaires ; un LLM utilisé
   autrement (classes, pré-étiquetage) n'est pas testé ici.
4. **Les économies d'étiquettes** (étiquettes pour égaler l'aléatoire à 450-470) vont de ~32 % à ~48 % pour Valora sur 4 jeux, et ne sont
   pas atteintes sur les tweets. Mais le mélange fait aussi bien (30-57 %) : l'économie n'est
   pas propre à Valora.

## Écarts au protocole, limites

- Critères de réfutation appliqués tels qu'écrits dans le protocole ; aucun écart à signaler
  sur les hypothèses.
- Un seul modèle cible (linéaire) et un seul régime (graine de 2/classe, 50 par tour). L'avantage
  de Valora peut changer avec un modèle cible neuronal ou un autre budget.
- Les résultats ne portent que sur ces 5 jeux de classification de textes courts ; deux regroupements d'étiquettes faits par l'auteur.
- La plateforme web n'utilise que l'embedding par hachage : ces résultats concernent la
  **bibliothèque** avec `multilingual-e5-base`, pas le site. Sa configuration réelle a été mesurée
  séparément (`platform_config/`, `platform_config/OPTIONS.md`) : gain net face au hasard sur 3 jeux sur 5.
- Le calcul du LLM a d'abord calé en mémoire (AlloProf, 5 exemples) ; relancé avec `logits_to_keep=1`
  (même résultat mathématique, les 6 fichiers déjà produits ont été conservés).
- Bitext est très gabarié (37 % de quasi-doublons) : il sert de cas « doublons », mais
  le dédoublonnage de Valora n'est pas activé par défaut et n'a pas été testé ici.
