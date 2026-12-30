# Quand utiliser Valora, et quand ne pas l'utiliser

Basé sur le [benchmark de l'étape 3](../benchmarks/credible/RESULTS.md) : 5 jeux publics (dont 2 en
français), 20 tirages appariés, départ à 2 exemples par classe, modèle cible TF-IDF + régression
logistique. Les limites sont dans ce rapport ; elles s'appliquent à tout ce qui suit.

## En une phrase

À budget égal, choisir les textes avec Valora fait nettement mieux que tirer au hasard sur 4 jeux
sur 5 (+0,03 à +0,06 de macro-F1 moyen sur la courbe, 20 tirages sur 20), mais **une méthode plus
simple, la diversité seule, obtient presque le même résultat (Valora garde un avantage de +0,004 à +0,011 d'AUC à embedding égal sur 4 jeux sur 5), et un mélange « les plus incertains,
puis le plus divers » égale ou bat Valora sur 3 jeux sur 5.**

## Utilisez Valora si

- Vous partez de **presque rien** (quelques exemples par classe) et ne voulez pas dépendre de
  l'incertitude d'un modèle encore mauvais : l'incertitude seule a fait **moins bien que
  l'aléatoire sur les 5 jeux** dans ce régime.
- Vous voulez une sélection **sans boucle d'entraînement** : un seul passage sur les embeddings,
  puis une liste de textes à annoter, avec le détail des signaux (difficulté, représentativité,
  bruit d'étiquette) pour chaque texte.
- Vos classes sont nombreuses et inégales (AlloProf, 13 classes, de 3 à 407 exemples : +0,03 d'AUC
  face à l'aléatoire, l'incertitude y est négative).
- Votre texte est en français ou en anglais et vous pouvez utiliser un bon embedding
  multilingue (`multilingual-e5-base`, défaut de la 0.2.0).

## Utilisez plutôt une méthode simple si

- **Vous n'avez besoin que de diversité** : la sélection par couverture seule (k-médoïdes /
  facility-location sur embeddings) est à 0,004-0,011 d'AUC de Valora. Si vous ne voulez pas
  configurer de proxy, prenez-la.
- **Vous pouvez entraîner un modèle à chaque tour** : « prendre les 5 × N textes les plus incertains,
  puis en garder N bien répartis » (mélange incertitude + diversité) a fait aussi bien ou mieux que
  Valora sur CLINC150, Bitext et les tweets, et il économise autant d'étiquettes (30-57 %).
- **Votre embedding est faible** (hachage lexical) : Valora y garde un petit avantage sur la
  diversité seule à embedding égal, mais le gain face au hasard est environ deux fois plus faible
  qu'avec un embedding multilingue (voir `benchmarks/credible/platform_config/OPTIONS.md`). C'est
  le cas de la plateforme web actuelle, qui n'utilise que l'embedding par hachage.

## N'utilisez pas Valora (ni aucune sélection) si

- Vos étiquettes sont **subjectives et bruitées** (sentiment de tweets) : sur les tweets français,
  aucune méthode n'a battu l'aléatoire ; autant annoter au hasard.
- Vous avez **déjà annoté plus que ~500 exemples** ou vous annotez tout : l'écart se resserre
  (voir les courbes), il n'y a rien à gagner à choisir.
- Vous pensiez **remplacer la sélection par un LLM** qui « devine » les textes utiles : le
  classement direct par un LLM local (Qwen3-4B, 0 ou 5 exemples par classe) a été **le pire de
  toutes les méthodes**, nettement sous l'aléatoire, même avec 5 exemples par classe offerts.
  (Test limité : classement unique, sans diversité ; pas d'usage du LLM pour pré-étiqueter.)

## Ce qui n'est pas démontré

- Aucun test sur d'autres modèles cibles (réseau de neurones, affinage d'un transformeur), d'autres
  tailles de lots, d'autres langues, ni de très gros pools.
- Les « économies d'étiquettes » (32-48 % pour Valora, sur 4 jeux) sont mesurées par rapport à
  l'aléatoire à ~450 étiquettes ; elles ne s'extrapolent pas à votre projet, et le mélange simple
  obtient autant. Le calculateur du site ne doit pas afficher mieux que cela (étape 5).
- Le dédoublonnage de Valora n'est pas testé ici ; en réglage (MASSIVE), il n'a rien apporté.
