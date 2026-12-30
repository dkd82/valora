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
