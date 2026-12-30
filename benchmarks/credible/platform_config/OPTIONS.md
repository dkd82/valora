# Options pour la plateforme : embeddings et diversité (mesures de l'étape 6)

Même protocole que `../RESULTS.md` : 20 tirages appariés (mêmes graines que l'étape 3), 5 jeux.
Résultats bruts : `options/results/`. Stratégies ajoutées à `run_benchmark.py` : `diversity_hash`,
`valora_e5small`, `diversity_e5small` ; `embed_small.py` calcule les embeddings e5-small.

AUC moyen face à l'aléatoire (différence appariée, moyenne des 5 jeux ; entre crochets : nombre de
jeux où l'IC à 95 % exclut 0 du bon côté) :

| Configuration | Gain moyen | Jeux avec gain net |
|---|---|---|
| Valora, hachage 256 d (plateforme actuelle) | +0,018 | 3 / 5 |
| Diversité seule, hachage | +0,013 | 3 / 5 |
| Valora, e5-small (471 Mo) | +0,034 | 4 / 5 |
| Diversité seule, e5-small | +0,032 | 5 / 5 |
| Valora, e5-base (1,1 Go) | +0,036 | 4 / 5 |
| Diversité seule, e5-base | +0,031 | 4 / 5 |

À embedding égal, Valora fait mieux que la diversité seule sur 4 jeux sur 5 avec le hachage
(+0,005 à +0,011) et sur 4 jeux sur 5 avec e5-small (+0,004 à +0,008, égalité sur BANKING77, perte de
0,009 sur les tweets). **Correction** : les rapports précédents comparaient Valora (hachage ou
proxy faible) à la diversité seule calculée sur e5-base ; l'écart venait de l'embedding, pas de
la méthode.

Passer du hachage à e5-small améliore Valora de +0,010 à +0,029 d'AUC selon le jeu (IC > 0 sur les 5).
Économies d'étiquettes (courbes moyennes) : plateforme actuelle 32/24/–/13/25 % (CLINC, BANKING,
tweets, AlloProf, Bitext) ; e5-small 39/42/1/20/40 % ; e5-base 40/48/–/32/37 %.

Coût mesuré (CPU 4 cœurs, textes courts d'environ 20 mots, PyTorch CPU dans un venv neuf) :
e5-small 334 textes/s, chargement 3 s ; e5-base 87 textes/s ; mémoire de pointe ~1,3 Go dans les
deux cas ; poids du modèle 471 Mo (small) / 1 112 Mo (base) ; PyTorch CPU + sentence-transformers
ajoutent ~1,2 Go à l'image. Des textes plus longs ralentissent d'autant.
