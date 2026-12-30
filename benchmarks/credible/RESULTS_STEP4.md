# Étape 4 : poids de couverture adaptatif, essai abandonné

Protocole : [PROTOCOL_STEP4.md](PROTOCOL_STEP4.md) (écrit avant les résultats, paire de
paramètres figée avant l'évaluation).

**Verdict : abandonné. La bibliothèque n'est pas modifiée.**

## Ce qui a été testé

`coverage_weight = 8 − 6 × r`, où `r` est le macro-F1 en validation croisée du proxy linéaire sur
les exemples déjà annotés (paire (2, 8) choisie sur MASSIVE parmi 5, 10 tirages).

## Résultats

Réglage (MASSIVE, 10 tirages) : l'adaptation dépasse le poids fixe 2,0 de +0,0006 à +0,0044 d'AUC
selon la paire et la langue, mais **pas** le poids fixe 4,0 de façon significative (meilleure paire :
+0,0013 en français, −0,0004 en anglais). La diversité seule fait aussi bien en anglais et mieux en français.

Évaluation (5 jeux de l'étape 3, 20 tirages appariés, un seul passage), différence d'AUC
`adaptatif (2, 8)` moins référence, avec IC à 95 % : voir `step4/evaluation_paired.txt`.

| Jeu | vs Valora (poids 2,0) | vs Valora (poids fixe 4,0) |
|---|---|---|
| CLINC150 | +0,0023 [+0,0004 ; +0,0043] | +0,0001 [−0,0013 ; +0,0017] |
| BANKING77 | −0,0028 [−0,0051 ; −0,0006] | −0,0004 [−0,0019 ; +0,0011] |
| Tweets français | +0,0047 [+0,0007 ; +0,0091] | +0,0005 [−0,0031 ; +0,0040] |
| AlloProf | −0,0021 [−0,0065 ; +0,0019] | +0,0007 [−0,0013 ; +0,0031] |
| Bitext | −0,0007 [−0,0013 ; −0,0002] | +0,0007 [+0,0001 ; +0,0013] |

Contrôle : `valora_strong` rejoué donne exactement les courbes de l'étape 3.

## Pourquoi c'est un échec

Critère fixé d'avance : gain ≥ +0,005 d'AUC avec IC strictement positif, sur ≥ 3 jeux sur 5,
contre le poids 2,0 **et** contre le poids fixe 4,0. Résultat : **0 jeu sur 5** (face au poids 4,0, le
meilleur écart est +0,0007), et deux écarts négatifs significatifs face au poids 2,0 (BANKING77, Bitext).

Les petits gains face au poids 2,0 s'expliquent en réalité par un poids de couverture plus élevé,
pas par l'adaptation : le poids fixe 4,0 les obtient aussi. L'idée « mesurer la fiabilité du proxy
pour pondérer » n'apporte rien de mesurable ici, sans doute parce que le signal de valeur est
faible même quand le proxy est bon (en réglage, la valeur seule est pire que l'aléatoire).

## Conséquences

- Aucun changement du code de `src/valora` ; `DEFAULT_COVERAGE_WEIGHT` reste à 2,0.
- Piste possible plus tard, non testée : un poids de couverture fixe plus élevé (4,0) donne
  entre −0,003 et +0,004 d'AUC face au poids 2,0 selon les jeux, un écart trop petit et de signe variable pour justifier un changement de défaut
  sans test sur d'autres jeux.
- La conclusion de l'étape 3 demeure : Valora fait mieux que l'aléatoire, mais la diversité seule
  et le mélange incertitude + diversité sont des alternatives presque aussi bonnes.
