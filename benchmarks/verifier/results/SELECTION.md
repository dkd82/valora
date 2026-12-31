# Choix de la méthode de Valora (MASSIVE, jeux de réglage)

Règle (PROTOCOL.md, section 7) : meilleur R@10 moyen, erreurs entre classes voisines à 5 %,
moyenné entre MASSIVE fr-FR et en-US, 20 tirages. Parmi les candidats à moins de 1 point du
meilleur, on prend le plus simple (ordre : label_noise, difficulty, mélange, valora_full).

| méthode | massive_fr | massive_en | moyenne |
|---|---|---|---|
| `valora_full` | 0.802 | 0.830 | 0.816 |
| `blend_w75` | 0.784 | 0.838 | 0.811 |
| `blend_w50` | 0.777 | 0.833 | 0.805 |
| `difficulty` | 0.762 | 0.805 | 0.783 |
| `blend_w25` | 0.739 | 0.817 | 0.778 |
| `label_noise` | 0.653 | 0.726 | 0.690 |
| `label_noise_k20` | 0.634 | 0.732 | 0.683 |
| `label_noise_k5` | 0.573 | 0.664 | 0.619 |

Candidats à moins de 1 point du meilleur (0.816) : `blend_w75`, `valora_full`.
**Méthode retenue : `blend_w75`.**

## Autres modes et taux sur MASSIVE
R@10 moyen des deux jeux, pour information ; ne sert pas au choix.

| méthode | neighbor 2 % | neighbor 5 % | neighbor 10 % | uniform 2 % | uniform 5 % | uniform 10 % |
|---|---|---|---|---|---|---|
| `blend_w25` | 0.852 | 0.778 | 0.583 | 0.982 | 0.963 | 0.849 |
| `blend_w50` | 0.874 | 0.805 | 0.631 | 0.988 | 0.975 | 0.850 |
| `blend_w75` | 0.881 | 0.811 | 0.641 | 0.988 | 0.976 | 0.842 |
| `difficulty` | 0.869 | 0.783 | 0.614 | 0.985 | 0.963 | 0.810 |
| `label_noise` | 0.793 | 0.690 | 0.530 | 0.970 | 0.909 | 0.641 |
| `label_noise_k20` | 0.780 | 0.683 | 0.524 | 0.975 | 0.947 | 0.750 |
| `label_noise_k5` | 0.772 | 0.618 | 0.453 | 0.897 | 0.699 | 0.522 |
| `valora_full` | 0.893 | 0.816 | 0.669 | 0.985 | 0.954 | 0.808 |
