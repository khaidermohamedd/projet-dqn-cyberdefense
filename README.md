# Améliorations de DQN pour la défense d'un réseau simulé

Mini-projet d'apprentissage par renforcement, encadré par Pr. Driss Ait Omar.
Hatim Elaalgi et Mohamed Khaider, décembre 2026.

Étude d'ablation de trois améliorations de DQN (Double DQN, Dueling, replay priorisé) en plan factoriel 2³,
sur un réseau de cinq hôtes défendu à partir d'alertes bruitées. Variation choisie : le taux de fausses alertes
(FPR 0,05 / 0,15 / 0,30). L'environnement est aussi un PDM explicite de 769 états, ce qui permet de calculer
exactement la valeur de chaque agent appris avec les méthodes du cours.

Le rapport est dans `rapport/rapport.pdf`. Le cadre est strictement défensif : aucune attaque réelle, seulement
une dynamique de propagation simulée.

## Installation

```
pip install -r requirements.txt
```

Ou avec Docker (Python 3.11, PyTorch CPU) :

```
docker build -t dqn-cyber .
docker run --rm -v "${PWD}:/work" dqn-cyber python -m pytest -q
```

## Organisation du dépôt

| Dossier / fichier | Contenu |
|---|---|
| `env/` | paramètres, PDM explicite (états, $P$, $r_{ia}$, $O(o\|i)$, $\mu$) et environnement Gymnasium |
| `exact/` | itération sur les valeurs, sur les politiques (Howard), programmation linéaire, évaluation exacte d'un agent, plafond sans mémoire |
| `baselines/` | politiques de référence (aléatoire et heuristiques) |
| `agent/` | réseau Q et Dueling, mémoire de rejeu uniforme et priorisée, agent DQN / Double DQN, graines |
| `train.py`, `run_campaign.py` | un entraînement ; une campagne complète (parallèle, avec reprise) |
| `analysis/` | statistiques, figures, analyses exploratoires, tableaux du rapport |
| `configs/` | hyperparamètres communs et réglage du pilote |
| `tests/` | tests unitaires (86) |
| `results/raw/` | résultats bruts de chaque entraînement (CSV par évaluation et par épisode, configuration JSON) |
| `results/analysis/`, `results/figures/` | tableaux et figures produits à partir des résultats bruts |
| `rapport/` | rapport (LaTeX, bibliographie, PDF) |
| `PROTOCOL.md` | protocole pré-enregistré, figé au tag `protocol-v1` |
| `DEVIATIONS.md` | écarts au protocole |
| `CONTRIBUTIONS.md` | journal des contributions |
| `docs/` | note de cadrage, vérifications, baisses et résultats négatifs |

## Lancer les expériences

| Commande | Rôle |
|---|---|
| `python train.py --double --per --fpr 0.15 --seed 3` | un entraînement (options `--double`, `--dueling`, `--per`) |
| `python run_campaign.py pilot` | pilote des hyperparamètres (DQN de base, graines 900 à 902) |
| `python run_campaign.py main` | campagne principale : 8 configurations × 10 graines, FPR 0,15 |
| `python run_campaign.py variation` | variation : 8 configurations × 10 graines, FPR 0,05 et 0,30 |
| `python calibrate.py` | scores exacts des références et actions de l'oracle |
| `python scripts/sanity_cartpole.py` | contrôle : DQN de base apprend CartPole |

Les campagnes ont tourné dans l'image Docker construite au tag `protocol-v1` (conditions exactes dans
`results/raw/main/RUN_INFO.md` et `results/raw/variation/RUN_INFO.md`).

## Reproduire les tableaux et les figures

Les résultats bruts sont versionnés : tout se reconstruit sans relancer d'entraînement.

```
python -m analysis.stats results/raw/main --h2 results/raw/variation --out results/analysis
python -m analysis.plots results/raw/main --h2 results/raw/variation --out results/figures
python -m analysis.exploratoire results/raw/main results/raw/variation --out results/analysis/exploratoire.csv
python -m exact.memoryless --out results/analysis/plafond_sans_memoire.csv
python -m analysis.rapport results/raw/main results/raw/variation --out rapport/genere
```

| Résultat | Fichier |
|---|---|
| $S$ final par configuration (moyenne, IC 95 %) | `results/analysis/configs.csv` |
| Effets factoriels (H1, H3, H4) et H2 | `results/analysis/effects.csv` |
| Courbes, classement, effets, H2 | `results/figures/` |
| Baisses de $S$ (exploratoire) | `results/analysis/exploratoire.csv` |
| Plafond des politiques sans mémoire (exploratoire) | `results/analysis/plafond_sans_memoire.csv` |
| Tableaux et chiffres du rapport | `rapport/genere/` |

Relancer un entraînement redonne le même fichier CSV, à la colonne `wall_time` près :

```
python train.py --double --dueling --per --fpr 0.15 --seed 0 --out results/raw/verif
```

## Utilisation de l'environnement

```python
from env import CyberDefenseEnv
from exact import evaluate_exact

env = CyberDefenseEnv(fpr=0.15, tpr=0.90, seed=0)
obs, info = env.reset(seed=0)                     # vecteur de 10 bits
obs, r, terminated, truncated, info = env.step(a)

q_table = agent.q_values(env.model.obs_vectors)  # (243, 16)
res = evaluate_exact(q_table.argmax(1), q_table, env.model)   # J, S, surestimation
```
