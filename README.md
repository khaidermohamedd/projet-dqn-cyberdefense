# Améliorations de DQN pour la cyberdéfense : environnement et méthodes exactes

Partie du Membre A : l'environnement simulé (défensif uniquement) et l'évaluation exacte
avec les méthodes du cours.

## Installation

```
pip install -r requirements.txt
```

Ou avec Docker (Python 3.11 + PyTorch CPU, tout se relance à l'identique) :

```
docker build -t dqn-cyber .
docker run --rm -v "${PWD}:/work" dqn-cyber python -m pytest -q
docker run --rm -v "${PWD}:/work" dqn-cyber python run_campaign.py main
```

## Agent DQN et expériences

| Commande | Rôle |
|---|---|
| `python -m pytest -q tests/test_agent.py tests/test_train.py` | tests de l'agent et de la boucle d'entraînement |
| `python train.py --double --per --fpr 0.15 --seed 3` | un entraînement (options `--double`, `--dueling`, `--per`) |
| `python run_campaign.py smoke` | les 8 configurations, 1 graine, 30k pas (vérification) |
| `python run_campaign.py pilot` | pilote des hyperparamètres (DQN de base, graines 900–902) |
| `python run_campaign.py main` | campagne principale : 8 configs × 10 graines, FPR 0,15 |
| `python run_campaign.py variation` | variation : 8 configs × 10 graines, FPR 0,05 et 0,30 |
| `python -m analysis.summary results/raw/main` | résumé des résultats bruts d'une campagne |
| `python scripts/sanity_cartpole.py` | contrôle : le DQN de base apprend CartPole |

| Fichier | Contenu |
|---|---|
| `agent/config.py`, `configs/base.json` | hyperparamètres communs aux 8 configurations + options `double`, `dueling`, `per` |
| `agent/networks.py` | réseau Q (MLP) et architecture Dueling |
| `agent/replay.py` | mémoire de rejeu uniforme et priorisée (sum-tree, poids d'importance) |
| `agent/dqn.py` | agent DQN : réseau cible, ε-greedy, cible Double DQN, perte de Huber pondérée |
| `agent/seeding.py` | graines séparées (environnement, agent, mémoire) et graines d'évaluation fixes |
| `agent/logger.py` | résultats bruts : `results/raw/<campagne>/<run>_eval.csv`, `_episodes.csv`, `_config.json` |
| `train.py`, `run_campaign.py` | un entraînement ; une campagne en parallèle avec reprise |
| `PROTOCOL.md` | protocole pré-enregistré (figé au tag `protocol-v1`) |

## Commandes

| Commande | Rôle |
|---|---|
| `python -m pytest -q` | 26 tests de l'environnement et des méthodes exactes (~1 min) |
| `python calibrate.py` | Scores exacts des références pour FPR 0,05 / 0,15 / 0,30 et actions de l'oracle |

## Structure

| Fichier | Contenu |
|---|---|
| `env/params.py` | Topologie (5 hôtes), statuts V/P/C/X, actions, paramètres (à figer au J5) |
| `env/model.py` | PDM explicite : 769 états, P[a] creuses, R[i,a] = r_ia, O(o\|i), μ |
| `env/cyber_env.py` | Environnement Gymnasium (même dynamique que `model.py`) |
| `exact/policy_eval.py` | V^α(f) = (I − αP(f))⁻¹R(f), stratégie induite f = O·Π, occupation actualisée |
| `exact/vi.py` | Itération sur les valeurs (Bellman) |
| `exact/pi.py` | Itération sur les politiques (Howard, critère actualisé) |
| `exact/lp.py` | Programmation linéaire (contrôle hors cours) |
| `exact/evaluator.py` | `evaluate_exact(policy_table, q_table, model)` → J, S, surestimation |
| `baselines/heuristics.py` | 4 politiques de référence sans mémoire |

## Pour le Membre B (contrat §7)

```python
from env import CyberDefenseEnv
from env.model import obs_index
from exact import evaluate_exact

env = CyberDefenseEnv(fpr=0.15, tpr=0.90, seed=0)
obs, info = env.reset(seed=0)                  # float32[10]
obs, r, terminated, truncated, info = env.step(a)

# Évaluation exacte : l'agent fournit une action par indice d'observation
q_table = agent.q_values(env.model.obs_vectors)   # (243, 16)
res = evaluate_exact(q_table.argmax(1), q_table, env.model)   # {"J", "S", "overestimation"}
```

`env.model.obs_vectors[o]` est le vecteur observé de l'indice `o`, et `obs_index(obs)` fait l'inverse.

## Documents

- `docs/PROJECT_PLAN_FR.html` : le plan de 3 semaines (à ouvrir dans un navigateur)
- `docs/Etat_avancement_01_Environnement_et_methodes_exactes.pdf` : explication détaillée de l'étape 1
- `CONTRIBUTIONS.md` : journal quotidien des contributions · `DEVIATIONS.md` : écarts au protocole

## Travailler à deux avec Git

```
git pull                      # avant de commencer
git add <fichiers>
git commit -m "message clair"
git push                      # à la fin de chaque séance
```

Chacun travaille surtout dans ses fichiers (A : `env/`, `exact/`, `baselines/` · B : `agent/`, `train.py`, `analysis/`),
ce qui évite les conflits. Lancer `python -m pytest -q` avant chaque push.

## Utilisation d'une IA

La première version de ce code a été écrite avec l'aide d'un assistant IA.
Comme l'exige l'énoncé, chaque membre doit pouvoir l'expliquer ligne par ligne.
