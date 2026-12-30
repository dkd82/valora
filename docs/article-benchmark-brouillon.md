# Quelles données annoter en premier ? Ce que 5 jeux publics et 20 tirages disent vraiment

> BROUILLON, non publié. Lieu et date de publication : **[À COMPLÉTER]**. Relecture par un tiers
> avant publication : **[À COMPLÉTER]**.

Annoter coûte cher. Plutôt que de tirer les textes au hasard, on peut choisir ceux qui apprendront
le plus à un modèle. J'ai construit Valora pour cela, puis j'ai cherché honnêtement à voir si ça
marche. Voici ce qui en est sorti, y compris ce qui ne m'arrange pas.

## Le protocole, écrit avant les résultats

- 5 jeux publics : CLINC150, BANKING77, Bitext (anglais), tweets français, AlloProf (français).
  Aucun n'a servi à régler l'algorithme (le réglage s'est fait sur MASSIVE).
- On part de 2 exemples annotés par classe, puis 9 tours de 50 exemples (~450 étiquettes).
- 20 tirages appariés : toutes les méthodes partent de la même graine. Intervalles de confiance à
  95 % par rééchantillonnage. Modèle cible : TF-IDF + régression logistique.
- 10 méthodes : aléatoire, incertitude, diversité seule, « incertitude puis diversité »,
  Valora (deux variantes de proxy et d'embedding), et un classement direct par un LLM local.

## Ce que j'ai trouvé

1. **Valora bat le hasard sur 4 jeux sur 5** (+0,03 à +0,06 de macro-F1 moyen sur la courbe), 20
   tirages gagnés sur 20 sur ces 4 jeux. Sur les tweets français, **aucune méthode ne bat le hasard**.
2. **L'incertitude seule, la méthode classique, fait moins bien que le hasard** quand on part de
   2 exemples par classe : le modèle est trop mauvais pour savoir ce qui l'embrouille.
3. **La diversité seule est presque aussi bonne que Valora** : Valora garde un petit avantage
   (+0,004 à +0,011 d'AUC) à embedding égal, sur 4 jeux sur 5. Un mélange simple « les 250 plus
   incertains, puis les 50 les plus divers » égale ou bat Valora sur 3 jeux sur 5.
4. **Demander à un LLM local de classer les textes utiles est la pire stratégie testée**, même avec
   5 exemples par classe donnés gratuitement (classement unique, sans diversité : test limité).
5. **Le choix de l'embedding pèse plus que l'algorithme** : passer d'un embedding par hachage à
   multilingual-e5-small double environ le gain moyen de Valora face au hasard (de +0,018 à +0,034).
6. **Ma propre hypothèse est réfutée** : je pensais que Valora serait plus robuste quand son proxy
   est mauvais. C'est faux. Et un essai de poids adaptatif à la fiabilité du proxy a été abandonné
   (aucun gain net sur 5 jeux, critère fixé d'avance).

## Une erreur corrigée en route

Une première version de mes résultats comparait Valora avec un embedding faible à la diversité
avec un embedding fort et concluait que « la diversité seule fait mieux ». L'écart venait de
l'embedding. À embedding égal, c'est Valora qui garde l'avantage. J'ai corrigé les rapports et le site.

## Limites

Un seul modèle cible linéaire ; des pools de 1,8 à 3 k textes ; classification de textes courts ;
deux regroupements d'étiquettes faits par moi ; économies d'étiquettes mesurées contre le hasard
à ~450 étiquettes seulement. Ces résultats n'ont pas été relus par un tiers.

## Que faire de tout cela

- Peu d'exemples annotés, classes nombreuses : Valora ou la diversité seule.
- Pas d'étiquettes du tout : diversité seule.
- Vous pouvez réentraîner à chaque tour : « incertitude puis diversité » est un excellent choix.
- Étiquettes subjectives et bruitées : annotez au hasard.

Tout est reproductible : code, protocole, données brutes et rapport dans
`benchmarks/credible/` du dépôt `dkd82/valora`.
