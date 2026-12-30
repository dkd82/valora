# Étape 4 : un seul essai d'amélioration (protocole écrit avant tout résultat)

## Idée testée (une seule)

Adapter le poids de la couverture (diversité) de Valora à la **fiabilité mesurée du proxy**.
À chaque tour, on mesure la fiabilité `r` du proxy sur les exemples déjà annotés (macro-F1 en
validation croisée stratifiée à 2 plis d'un classifieur linéaire sur les embeddings, entre 0 et 1),
puis `coverage_weight = c_hi − (c_hi − c_lo) × r` : proxy peu fiable → plus de diversité ; proxy
fiable → plus de poids sur la valeur. Rien d'autre ne change.

## Séparation des données

- **Réglage** : MASSIVE fr-FR et en-US (18 scénarios), 10 tirages appariés. C'est là, et seulement
  là, que `(c_lo, c_hi)` est choisi, dans la grille {(1,4), (2,8), (1,8), (0.5,4), (2,4)}.
- **Évaluation** : les 5 jeux de l'étape 3, jamais utilisés pour régler cette règle. La paire
  `(c_lo, c_hi)` retenue est **figée avant** de les lancer. Un seul passage, pas de seconde chance.
- Mêmes tirages appariés (20), mêmes graines, mêmes tours que l'étape 3.

## Témoins obligatoires

- `valora_strong` (poids 2,0, défaut actuel) ; `valora_cov4` (poids fixe 4,0) : pour savoir si
  un gain vient de l'adaptation ou simplement d'un poids de couverture plus élevé ;
  diversité seule ; mélange incertitude + diversité.
- Sur MASSIVE, le candidat n'est retenu pour l'évaluation que s'il bat le meilleur poids fixe
  (2,0 ou 4,0) en AUC ; sinon on abandonne sans toucher aux 5 jeux.

## Critère de décision (fixé d'avance)

On **garde** l'amélioration seulement si, sur les 5 jeux d'évaluation, par rapport à
`valora_strong` **et** à `valora_cov4` :
1. différence d'AUC appariée moyenne ≥ +0,005 avec IC à 95 % strictement positif, sur au moins 3 jeux sur 5 ;
2. aucun jeu où la différence est significativement négative de plus de −0,005.

Sinon : on **abandonne**, on ne change rien à la bibliothèque, et l'échec est documenté.

## Addendum : résultat du réglage (MASSIVE), avant l'évaluation

AUC moyen sur 10 tirages (fr / en) : poids fixe 2,0 : 0,5668 / 0,6204 ; poids fixe 4,0 : 0,5700 /
0,6214 ; adaptatif (2, 8) : 0,5713 / 0,6211 ; autres paires adaptatives : au mieux 0,5702 / 0,6195.
La diversité seule fait 0,5737 / 0,6203. La meilleure paire est **(2, 8)** ; elle dépasse le
meilleur poids fixe (4,0) de seulement +0,0013 (fr, IC [−0,0017 ; +0,0041]) et −0,0004 (en) :
**le critère « battre le meilleur poids fixe » est franchi de justesse en moyenne, sans signification
statistique.** L'évaluation est lancée quand même, parce qu'elle ne coûte que du calcul et que la
décision finale repose sur les 5 jeux. Paire figée : `(c_lo, c_hi) = (2, 8)`. Données :
`step4/tuning_massive/`.
