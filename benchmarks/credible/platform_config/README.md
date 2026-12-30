# Configuration par défaut de la plateforme web

La plateforme n'utilise que l'embedding par hachage (256 dimensions) avec le proxy linéaire et un
poids de couverture de 2,0. Ce n'est pas la configuration du rapport principal (e5-base).
Mesure faite avec le même protocole que `../RESULTS.md` (20 tirages appariés, mêmes graines), stratégie
`valora_platform` de `run_benchmark.py`. Résumé : `summary.json` (`python summarize.py results`).

| Jeu | AUC Valora (plateforme) − aléatoire, IC 95 % | Étiquettes économisées* |
|---|---|---|
| CLINC150 | +0,045 [+0,040 ; +0,051] | 32 % |
| BANKING77 | +0,027 [+0,021 ; +0,033] | 24 % |
| Bitext | +0,021 [+0,018 ; +0,025] | 25 % |
| AlloProf | +0,001 [−0,006 ; +0,008] (non significatif) | 13 % (non fiable) |
| Tweets français | −0,008 [−0,016 ; +0,000] | non atteint |

\* étiquettes nécessaires pour égaler le macro-F1 final de l'aléatoire (~450 étiquettes), sur la courbe moyenne.

**Correction (étape 6)** : une version précédente de cette note affirmait que la diversité seule fait
mieux que cette configuration sur les 5 jeux. C'était faux : la diversité était calculée avec les
embeddings e5, pas avec le hachage. À embedding égal (hachage), Valora fait mieux que la diversité
seule sur 4 jeux sur 5 (+0,005 à +0,011 d'AUC). Voir `OPTIONS.md`.
