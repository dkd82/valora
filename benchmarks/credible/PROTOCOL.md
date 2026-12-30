# Protocole du benchmark crédible (écrit AVANT les résultats)

Ce fichier est commité avant la première exécution sur les jeux de publication. Rien de ce qui
est décrit ici n'est ajusté après avoir vu les résultats ; tout écart sera listé dans le rapport.

## Jeux (publication, aucun n'a servi au réglage)

| Jeu | Langue | Licence | Pool / test | Classes | Pourquoi |
|---|---|---|---|---|---|
| CLINC150 (8 domaines) | en | CC BY 3.0 | 3 000 / 2 000 | 8 | continuité avec l'ancien benchmark |
| BANKING77 (7 équipes) | en | CC BY 4.0 | 3 000 / 2 000 | 7 | idem ; regroupement fait par l'auteur |
| Tweets français (sentiment) | fr | CC BY 3.0 | 1 839 / 870 | 3 | français, texte court et bruité |
| AlloProf (matières) | fr | MIT | ≈1 790 / ≈770 | 13 | français, classes rares (de 4 à 582 exemples) |
| Support client Bitext | en | CDLA-Sharing-1.0 | 3 000 / 2 000 | 11 | doublons (8 % exacts, gabarits) et classes inégales |

Exclu : MASSIVE (réglage). MTOP exclu : licence non vérifiable.

## Protocole commun

- Modèle cible : TF-IDF (1-2 grammes) + régression logistique équilibrée (comme l'ancien benchmark).
- Graine : 2 exemples par classe tirés au hasard ; puis 9 tours de 50 exemples (450 étiquettes).
- **20 tirages appariés** : tous les concurrents partagent la même graine initiale.
- Mesure : macro-F1 sur le test isolé après chaque tour ; courbe complète selon le budget.
- Statistiques : différence appariée avec intervalle de confiance bootstrap à 95 % (10 000
  rééchantillonnages des tirages) ; AUC = macro-F1 moyen sur les 10 points de la courbe.
- Embeddings de Valora : `intfloat/multilingual-e5-base` (défaut 0.2.0). Réglages de Valora :
  défauts 0.2.0 (poids de couverture 2,0, proxy linéaire, pas de dédoublonnage). Aucun
  hyperparamètre n'est modifié par jeu.

## Concurrents

1. Aléatoire. 2. Incertitude (entropie du modèle cible). 3. Diversité seule (couverture, mêmes
embeddings). 4. Mélange incertitude + diversité (les 5×50 plus incertains, puis couverture).
5. Valora, proxy fort (e5-base + linéaire). 6. Valora, proxy faible (hachage lexical 256 d + k-NN).
7. Incertitude du proxy fort. 8. Incertitude du proxy faible. 9-10. Classement direct par un LLM
ouvert local (Qwen3-4B-Instruct-2507, Apache-2.0), avec 0 puis 5 exemples par classe dans
l'instruction ; classement calculé une fois par jeu (statique). Les exemples de l'instruction 5-shot
ne sont **pas** comptés dans le budget : c'est un avantage donné au LLM.

## Hypothèses (à réfuter honnêtement)

- H1 : Valora bat l'aléatoire en AUC sur la majorité des jeux.
- H2 : Valora (proxy faible) perd moins face à Valora (proxy fort) que l'incertitude du proxy faible
  ne perd face à l'incertitude du proxy fort : Valora serait plus robuste à un mauvais proxy.
- H3 (de l'auteur, la plus fragile) : Valora est au moins aussi bon que l'incertitude du modèle cible.

Critères de réfutation : H1 est réfutée si l'intervalle à 95 % de Valora − aléatoire contient 0
ou est négatif sur au moins 3 jeux sur 5. H2 est réfutée si l'écart de dégradation n'est pas
significatif (IC contenant 0) sur au moins 3 jeux sur 5. H3 est réfutée si l'incertitude du modèle
cible bat Valora (IC strictement positif) sur au moins 3 jeux sur 5.

## Limites déclarées d'avance

Un seul modèle cible (linéaire), pools de 1,8 à 3 k, classes regroupées par l'auteur pour deux
jeux, test parfois proche du pool (Bitext, gabarits), un seul LLM, classement LLM statique.
