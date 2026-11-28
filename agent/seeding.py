"""Graines : flux aléatoires SÉPARÉS pour l'environnement, l'agent et l'évaluation.

Une seule graine d'entraînement s (0..9) engendre trois sous-graines indépendantes
(numpy.random.SeedSequence.spawn), donc changer l'agent ne change pas la suite des
attaques, et l'évaluation ne consomme pas l'aléa de l'entraînement.

Les épisodes d'évaluation Monte-Carlo utilisent des graines FIXES (10 000 + k),
identiques pour toutes les configurations : comparaison appariée, et jamais les
graines de l'entraînement (erreur fréquente de l'énoncé).
"""
import random

import numpy as np
import torch

EVAL_SEED_OFFSET = 10_000      # graines des épisodes d'évaluation : 10 000, 10 001, ...
PILOT_SEEDS = (900, 901, 902)  # graines du pilote d'hyperparamètres (jamais réutilisées)
TEST_SEEDS = tuple(range(10))  # graines de la campagne principale


def split_seed(seed: int) -> dict:
    """Graine d'entraînement -> sous-graines entières pour env, agent (torch/numpy), replay."""
    env_ss, agent_ss, replay_ss = np.random.SeedSequence(seed).spawn(3)
    as_int = lambda ss: int(ss.generate_state(1)[0])
    return {"env": as_int(env_ss), "agent": as_int(agent_ss), "replay": as_int(replay_ss)}


def eval_seeds(n: int) -> list:
    """Graines des n épisodes d'évaluation (mêmes pour toutes les configurations)."""
    return [EVAL_SEED_OFFSET + k for k in range(n)]


def seed_everything(seed: int) -> None:
    """Fixe les générateurs globaux (Python, NumPy, PyTorch) et le déterminisme CPU."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
