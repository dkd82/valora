# Étape 2 : réglage des défauts (données de RÉGLAGE uniquement)

Jeu : MASSIVE fr-FR et en-US (CC BY 4.0), `benchmarks/tuning_massive.py`. Ces données ont servi à
choisir des défauts : **elles ne doivent jamais servir à publier un résultat** (voir `../DATASETS.md`).

Protocole de sélection : pool de 1 500 énoncés, 18 domaines (`scenario`), graine de 3 exemples par
classe, 5 tours de 60, modèle cible TF-IDF + régression logistique équilibrée (comme le benchmark
public), test de 2 000 énoncés, **10 tirages appariés** (même graine initiale pour toutes les
stratégies). « AUC » = macro-F1 moyen sur les 6 points de la courbe. Les ± sont des erreurs
standard sur les différences appariées. 10 tirages sur un seul jeu : indicatif, pas définitif.

## 1. Modèle d'embeddings

Sonde linéaire (régression logistique sur embeddings figés, 60 intentions, macro-F1, 5 tirages) :

| Modèle (licence, dim) | fr 5/cl. | fr 20/cl. | en 5/cl. | en 20/cl. | textes/s CPU |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (Apache-2.0, 384) | 0,444 | 0,566 | 0,644 | 0,737 | 1 314 |
| paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0, 384) | 0,554 | 0,650 | 0,621 | 0,710 | 1 127 |
| paraphrase-multilingual-mpnet-base-v2 (Apache-2.0, 768) | 0,588 | 0,687 | 0,645 | 0,731 | n.m. |
| multilingual-e5-small (MIT, 384) | 0,553 | 0,685 | 0,617 | 0,716 | n.m. |
| **multilingual-e5-base (MIT, 768)** | 0,596 | 0,711 | 0,645 | 0,749 | 202 |
| bge-m3 (MIT, 1024) | **0,662** | **0,756** | 0,697 | 0,793 | 89 |
| Qwen3-Embedding-0.6B (Apache-2.0, 1024) | 0,637 | 0,718 | 0,695 | 0,770 | 64 |

(CPU 24 cœurs, énoncés courts. « n.m. » : non mesuré.)

all-MiniLM-L6-v2 est nettement plus faible en français (−0,11 à −0,22 de macro-F1 face aux
modèles multilingues à 5 exemples par classe).

Effet sur la sélection Valora (AUC moyenne, fr-FR ; aléatoire = 0,498, incertitude = 0,477) :

| Modèle | AUC Valora | Valora − aléatoire (appariée) | victoires |
|---|---|---|---|
| all-MiniLM-L6-v2 | 0,517 | +0,019 ± 0,004 | 10/10 |
| paraphrase-multilingual-MiniLM-L12-v2 | 0,511 | +0,013 ± 0,003 | 9/10 |
| **multilingual-e5-base** | **0,533** | **+0,035 ± 0,002** | 10/10 |
| bge-m3 | 0,517 | +0,019 ± 0,003 | 9/10 |

**Décision : défaut = `intfloat/multilingual-e5-base`** (MIT). Meilleure AUC de sélection, bon
compromis qualité/coût (2,3× plus rapide que bge-m3), préfixe `query: ` géré par la bibliothèque.
bge-m3 est le meilleur en sonde (+0,07) mais pas en sélection, et il est 2,3× plus lent et 2 Go.
Non retenus : EmbeddingGemma (licence Gemma, restrictive), jina-embeddings-v3 (CC BY-NC).

## 2. Poids de couverture (modèle e5-base)

| Poids | AUC fr | AUC en |
|---|---|---|
| 0 (valeur seule) | 0,458 | 0,524 |
| 0,5 | 0,493 | 0,555 |
| 1,0 | 0,519 | 0,577 |
| **2,0** | 0,533 | 0,585 |
| 4,0 | 0,537 | 0,586 |

Plus de couverture est mieux jusqu'à un plateau vers 2–4. cw 2 − cw 1 : +0,014 ± 0,002 (fr),
+0,008 ± 0,003 (en). **Défaut commun = 2,0.** À noter : la valeur seule (poids 0) fait *moins bien
que l'aléatoire* (0,458 contre 0,498) ; l'essentiel du gain de Valora vient de la couverture.

## 3. Proxy

linéaire 0,533, k-NN 0,537 (écart −0,004 ± 0,002 : non concluant). **Défaut commun = linéaire**
(déjà celui de l'estimateur, du pipeline et de la plateforme), sans preuve qu'un autre soit meilleur.

## 4. Dédoublonnage (e5-base, fr-FR)

| Seuil | Différence d'AUC vs sans dédoublonnage (données réelles) | avec 50 % de doublons simulés |
|---|---|---|
| 0,98 | −0,001 ± 0,001 | −0,000 ± 0,001 |
| 0,95 | +0,001 ± 0,003 | +0,001 ± 0,001 |
| 0,90 | **−0,012 ± 0,003** | −0,004 ± 0,003 |

Aucun gain, même avec des doublons ajoutés : la couverture évite déjà de choisir des quasi-copies.
Un seuil de 0,90 fait perdre de la qualité. **Décision : dédoublonnage désactivé par défaut**
(test `tests/test_defaults.py`). Limite : doublons simulés (copies exactes), pas un vrai jeu
bruité ; à revérifier à l'étape 3 sur un jeu publié avec doublons réels.

## Reproduire

Voir l'en-tête de `benchmarks/tuning_massive.py`. Les CSV et courbes de ce dossier sont les
sorties brutes.
