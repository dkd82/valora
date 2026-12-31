# Protocole « Vérifier » : retrouver les étiquettes probablement fausses

Écrit et commité **avant** tout résultat de cette étude. Toute modification ultérieure se fait par
un nouveau commit daté, avec la raison, et ne change pas le critère de réussite (section 8).

## 1. Question

Valora garde deux fonctions : « Choisir » (quels textes annoter en premier, existante) et
« Vérifier » (quelles étiquettes sont probablement fausses). Cette étude doit prouver, ou non, que
« Vérifier » mérite d'être construite. Elle ne produit ni CLI, ni rapport, ni page web.

## 2. Données

| Rôle | Jeu | Langue | Licence (à confirmer sur la fiche avant le premier calcul) |
|---|---|---|---|
| **Réglage** | MASSIVE fr-FR et en-US, étiquette = `intent` (60 classes) | fr, en | CC BY 4.0 |
| Publication | tweets_fr (`mteb/tweet_sentiment_multilingual`, french) | **fr** | CC BY 3.0 |
| Publication | alloprof_fr (`mteb/AlloProfClusteringS2S`) | **fr** | MIT |
| Publication | CLINC150 (8 domaines) | en | CC BY 3.0 |
| Publication | BANKING77 (7 équipes) | en | CC BY 4.0 |
| Publication | bitext_en (support client) | en | CDLA-Sharing-1.0 |
| Publication, **si possible** | un jeu dont les vraies erreurs sont connues et validées par des humains (cible : les corrections publiées pour des jeux de texte courants) | à voir | à vérifier ; exclu s'il n'est pas obtenable avec une licence claire |

- Les cinq jeux de publication sont les mêmes que ceux du benchmark « Choisir » (`benchmarks/credible/datasets.py`,
  mêmes tirages fixes de 3 000 textes au plus). Ils n'ont servi à aucun réglage de « Vérifier ».
- **Aucun réglage sur un jeu de publication.** Le choix de la méthode et de ses paramètres se fait sur MASSIVE seulement.
- Le jeu aux vraies erreurs est rapporté **à part** et n'entre pas dans le critère de réussite
  (on ne sait pas à l'avance s'il sera disponible).
- **Divulgation.** Avant ce protocole, un essai rapide a été vu sur BANKING77 et CLINC150 (3 tirages, 5 % d'erreurs entre classes voisines,
  10 % relus) : difficulty 72 et 84 %, label_noise 59 et 61 %, Cleanlab 77 et 82 %. Il n'est pas publié, n'a servi à fixer aucun paramètre
  ci-dessous, et ses jeux sont rapportés ici comme les autres.

## 3. Embeddings et entrées

- Toutes les méthodes à base d'embeddings utilisent le même modèle : `intfloat/multilingual-e5-base` (défaut de la bibliothèque), embeddings normalisés, calculés une fois par jeu.
- Chaque méthode reçoit **uniquement** les textes (ou leurs embeddings) et les étiquettes bruitées. Aucune ne voit les étiquettes d'origine ni le masque des erreurs.

## 4. Méthodes comparées

Dans chaque cas, un score plus haut = étiquette plus suspecte.

1. `label_noise` : `valora.signals.label_noise`, k = 10.
2. `difficulty` : `valora.signals.difficulty` sans `seed_idx` (proxy linéaire hors échantillon, 5 plis).
3. `valora_full` : `ValueEstimator().score(X, labels)` avec les poids par défaut.
4. `lr_oof` : 1 − P(étiquette bruitée) d'une régression logistique scikit-learn **sans standardisation** (paramètres par défaut), hors échantillon, `StratifiedKFold` à 5 plis (réduits au plus petit effectif de classe, minimum 2), `random_state=0`. C'est la même `pred_probs` que celle donnée à Cleanlab.
5. `cleanlab` : Cleanlab (version épinglée dans `requirements.txt`) sur `pred_probs` de `lr_oof`. Classement : d'abord les exemples signalés par `find_label_issues(filter_by="prune_by_noise_rate")`, puis les autres, chaque groupe trié par `get_label_quality_scores(method="normalized_margin")` croissant. Une seule variante, fixée maintenant.
6. `llm_local` : Qwen3-4B-Instruct-2507 (Apache-2.0), exécuté en local, sans exemples. Le prompt donne le texte et la liste numérotée des classes (noms lisibles tirés de la fiche du jeu, fixés avant le calcul) ; le score est 1 − P(classe de l'étiquette), lue sur les probabilités du jeton de réponse. Il est calculé une fois par texte, indépendamment des étiquettes.
7. `random` : permutation tirée par le tirage (appariée).

**Variantes candidates de Valora, évaluées sur MASSIVE seulement** (section 7) : `label_noise` avec k ∈ {5, 10, 20} ;
mélanges `w × rang(difficulty) + (1 − w) × rang(label_noise)` avec w ∈ {0,25 ; 0,5 ; 0,75} ; plus les méthodes 1, 2 et 3.
Sur les jeux de publication, on rapporte les méthodes 1, 2, 3 **et** la variante retenue sur MASSIVE.

**Cleanlab** sert seulement de point de comparaison : dépendance de `benchmarks/verifier/requirements.txt`,
jamais de la bibliothèque `valora-dc`. Licence lue sur le paquet publié (PyPI) et notée dans `RESULTS.md` avant publication ;
si elle n'autorise pas l'usage de benchmark, Cleanlab est retiré de la publication et le critère est déclaré non évaluable.

## 5. Erreurs simulées

- Taux : 2 %, 5 %, 10 % des textes (arrondi à l'entier, au moins un).
- Les textes corrompus sont tirés uniformément sans remise.
- **Uniformes** : la nouvelle étiquette est tirée uniformément parmi les autres classes.
- **Entre classes voisines** : la nouvelle étiquette est tirée uniformément parmi les 3 classes les plus proches de la classe d'origine
  (2 s'il n'y a que 3 classes). La proximité est définie par la similarité cosinus des **centroïdes TF-IDF** (mots, 1 à 2-grammes, `sublinear_tf`, accents retirés)
  des classes, calculés sur les étiquettes d'origine. TF-IDF n'est l'embedding d'aucune méthode comparée.
- Un tirage fixe l'ensemble des textes corrompus et leurs nouvelles étiquettes ; **toutes les méthodes reçoivent exactement les mêmes étiquettes bruitées** (plan apparié).
  La graine est `SeedSequence([base, tirage, mode, taux])`, avec `base = 5000` pour MASSIVE et `base = 7000` pour la publication.

## 6. Mesures

- **R@5 et R@10** : part des erreurs simulées présentes parmi les 5 % ou 10 % de textes les mieux classés (budget de relecture = `ceil(0,05 n)` ou `ceil(0,10 n)`).
- **P@100** : part de vraies erreurs parmi les 100 premiers signalements.
- Les égalités de score sont départagées par une permutation fixe du tirage, identique pour toutes les méthodes.
- 20 tirages appariés par (jeu, mode, taux). Moyenne et **intervalle à 95 % de Student (19 degrés de liberté)** ; mêmes intervalles pour les différences appariées avec Cleanlab et avec le hasard.
- Limite à déclarer : les tirages varient les erreurs sur un échantillon et des embeddings fixes ; les intervalles ne couvrent pas la variation entre échantillons de textes.

## 7. Choix de la méthode sur MASSIVE

- Pour chaque candidat de la section 4 : R@10 moyen, erreurs entre classes voisines à 5 %, sur 20 tirages, moyenné entre MASSIVE fr-FR et en-US.
- Le meilleur candidat est **la méthode retenue**. Si l'écart avec le suivant est inférieur à 1 point, on prend la plus simple (ordre : `label_noise`, `difficulty`, mélange, `valora_full`).
- Le choix est écrit dans `SELECTION.md` et commité **avant** de lancer la publication. Il n'est plus modifié.
- Les autres taux et modes sur MASSIVE sont rapportés mais ne servent pas à choisir.

## 8. Critère de réussite (fixé maintenant, ne change pas)

Sur **chaque** jeu français de publication (tweets_fr, alloprof_fr), avec 5 % d'erreurs entre classes voisines et 10 % des textes relus (R@10, moyenne des 20 tirages) :

1. la méthode retenue retrouve **au moins 60 %** des erreurs ;
2. elle est **au maximum 5 points sous Cleanlab** (R@10 Cleanlab − R@10 méthode retenue ≤ 0,05).

Les deux conditions sur les deux jeux. Sinon : critère non atteint, sans second essai sur un autre réglage. Les bornes basses des intervalles sont données en plus.
Les résultats sur les jeux anglais et sur le jeu aux vraies erreurs sont rapportés, mais ne modifient pas le verdict.

## 9. Point d'arrêt

À la fin : résultats complets, bons ou mauvais, et recommandation (construire « Vérifier » ou l'abandonner). Aucune CLI, aucun rapport ni aucune page web avant accord du mainteneur.

## 10. Reproduction

Environnement et versions dans `requirements.txt`. Les jeux sont téléchargés depuis leurs sources publiques ; rien n'est redistribué.
Les scripts sont dans ce dossier ; les résultats bruts, `RESULTS.md` et `SELECTION.md` y seront ajoutés après le protocole.
