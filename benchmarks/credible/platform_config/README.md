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

Sur les 5 jeux, la **diversité seule** fait mieux que cette configuration de Valora (AUC supérieur de
0,002 à 0,028) : voir `results/`.
