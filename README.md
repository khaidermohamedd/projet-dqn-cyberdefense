# Améliorations de DQN pour la cyberdéfense : environnement et méthodes exactes

Partie du Membre A : l'environnement simulé (défensif uniquement) et l'évaluation exacte
avec les méthodes du cours.

## Installation

```
pip install -r requirements.txt
```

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
