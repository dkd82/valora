# Jeux de données : réglage et publication

Règle : **un jeu qui a servi à choisir un réglage ne sert jamais à publier un résultat.**

| Usage | Jeu | Licence | Statut |
|---|---|---|---|
| Réglage (défauts de la bibliothèque) | MASSIVE fr-FR et en-US (`AmazonScience/massive`) | CC BY 4.0 | utilisé à l'étape 2 : modèle d'embeddings, poids de couverture, proxy, dédoublonnage |
| Réglage | Pool synthétique `benchmarks/tasks.py` | n/a | historique, utilisé pour les premiers défauts |
| Publication | CLINC150, BANKING77 | CC BY, CC BY 4.0 | **réservés à la publication**. Aucun réglage fait dessus à l'étape 2. Les défauts publiés au benchmark public d'origine (poids de couverture 2,0, proxy linéaire) ont été choisis avant ; les changer sur la base de ces jeux invaliderait la comparaison. |
| Publication (étape 3) | à choisir : [À COMPLÉTER] | à vérifier | doit exclure MASSIVE |

Les scripts de réglage sont dans `benchmarks/tuning_massive.py`. Ils portent un avertissement en
tête de fichier.
