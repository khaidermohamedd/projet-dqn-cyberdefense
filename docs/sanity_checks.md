# Vérifications avant les campagnes

## 1. Tests automatiques
`python -m pytest -q` : environnement et méthodes exactes (26 tests), agent (23 tests), boucle
d'entraînement et grilles d'expériences (11 tests).

Test le plus parlant pour l'agent : **convergence vers Q\*** sur le PDM du TD2 (Ex. 2, α = 1/2). Avec des
observations one-hot et un comportement uniforme, le DQN retrouve Q\*(1,·) = (4,375 ; 5,5) et
Q\*(2,·) = (4,75 ; 8) à 0,25 près, et la stratégie optimale (a2, a2) obtenue par itération sur les valeurs.

## 2. CartPole (DQN de base)
`python scripts/sanity_cartpole.py --seed s` (50 000 pas, η = 10⁻³, mise à jour à chaque pas, cible tous les 500 pas).

| Graine | Retour glouton (20 épisodes) | Critère ≥ 195 |
|---|---|---|
| 0 | 391,0 ± 60,2 | oui |
| 1 | 135,6 ± 4,8 | non |
| 2 | 128,4 ± 2,2 | non |

Une politique aléatoire obtient ≈ 22 : le DQN apprend dans les trois cas (×6 à ×18), mais la politique
gloutonne finale est instable d'une graine à l'autre, ce qui est connu pour DQN sur CartPole. Un premier essai
avec les réglages de CleanRL (η = 2,5·10⁻⁴, une mise à jour tous les 10 pas, 200 000 pas) n'apprenait pas
(9,4) : avec ~19 000 mises à jour seulement, l'agent n'avait pas le temps de converger.
Conclusion : la boucle d'apprentissage fonctionne ; la variabilité entre graines confirme l'intérêt de
10 graines par configuration.

## 3. Smoke test sur l'environnement (`python run_campaign.py smoke`)
8 configurations, 1 graine, 30 000 pas, FPR 0,15 (résultats bruts : `results/raw/smoke/`).
Toutes les configurations tournent sans erreur et apprennent (S entre 0,42 et 0,65, au niveau des meilleures
heuristiques). Une seule graine ne permet aucune comparaison entre configurations.

Observation utilisée pour le protocole : le S du dernier point d'évaluation oscille beaucoup (pour `double`,
0,415 au dernier point contre 0,534 en moyenne sur la course) ; la métrique principale est donc la moyenne des
5 dernières évaluations (voir `PROTOCOL.md` §6).

Durée : ≈ 190–230 s pour 30 000 pas avec 8 entraînements en parallèle, soit ≈ 16–19 min pour 150 000 pas.

## 4. Test de relance depuis un clone neuf (après les campagnes, 29/11/2026)

But : vérifier qu'une personne qui part du dépôt obtient les mêmes résultats. Clone neuf de la branche
`hatim-ELAALGI` (commit `ca3c4e7`) dans un dossier vide, image reconstruite depuis le `Dockerfile`, puis :

| Étape | Résultat |
|---|---|
| `python -m pytest -q` | 74 tests réussis (2 min) |
| `python train.py --double --dueling --per --fpr 0.15 --seed 0` (150 000 pas) | S final = 0,631 ; 442 s |
| comparaison avec `results/raw/main/double+dueling+per_fpr0.15_s0_eval.csv` | 31 évaluations sur 31 identiques, toutes les colonnes sauf `wall_time` ; fichier des épisodes identique |
| `analysis.stats`, `analysis.exploratoire`, `analysis.plots` sur les CSV bruts | `configs.csv`, `effects.csv` et `exploratoire.csv` identiques aux fichiers versionnés ; les 8 figures sont reproduites |

Limite : la relance a été faite sur la machine de la campagne principale (même processeur). L'identité au
bit près sur un autre processeur n'est pas vérifiée ; les tableaux et figures, eux, ne dépendent que des CSV.

## 5. Relance sur une autre machine (29/11/2026)

But : lever la limite du §4. Arbre propre de la PR #5 (commit `7cae4c6`), image `dqn-cyber` construite au tag
(sha256:7c9c2481…), sur la machine de la campagne de variation :

| | Campagne principale | Relance |
|---|---|---|
| Processeur | Intel Core i7-10750H | Intel Core i7-10700K |
| Python dans l'image | 3.11.16 | 3.11.18 |

| Étape | Résultat |
|---|---|
| `python -m pytest -q` | 74 tests réussis (104 s) |
| `python train.py --double --dueling --per --fpr 0.15 --seed 0` (150 000 pas) | S final = 0,631 ; 510 s (deux autres calculs en parallèle) |
| comparaison avec `results/raw/main/double+dueling+per_fpr0.15_s0_{eval,episodes}.csv` | 31 évaluations sur 31 et 2 074 épisodes sur 2 074 identiques, toutes les colonnes sauf `wall_time` |

Conclusion : un entraînement est reproductible au bit près sur deux processeurs différents et avec deux
versions de correctif de Python (un seul run vérifié : c'est un contrôle, pas une preuve générale).
