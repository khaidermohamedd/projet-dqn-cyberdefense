"""Mémoire de rejeu (experience replay, Mnih et al. 2015).

Tampon circulaire de taille fixe : quand il est plein, la transition la plus ancienne
est écrasée. Chaque transition stocke (x, a, r, x', fin_réelle).

fin_réelle (« done » dans la cible) vaut 1 SEULEMENT si l'épisode s'est arrêté sur un
état terminal (base de données compromise). Une troncature à l'horizon T n'est PAS une
fin réelle : la cible doit alors amorcer avec alpha * max Q(x') (erreur fréquente).
"""
import numpy as np


class UniformReplay:
    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0            # prochain emplacement à écrire
        self.size = 0           # nombre de transitions stockées
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def add(self, obs, action, reward, next_obs, done):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.dones[i] = next_obs, float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def _batch(self, idx):
        return {"obs": self.obs[idx], "actions": self.actions[idx], "rewards": self.rewards[idx],
                "next_obs": self.next_obs[idx], "dones": self.dones[idx], "idx": idx}

    def sample(self, batch_size: int, beta: float = 1.0):
        """Tirage uniforme avec remise. Poids d'importance tous égaux à 1."""
        idx = self.rng.integers(0, self.size, size=batch_size)
        b = self._batch(idx)
        b["weights"] = np.ones(batch_size, dtype=np.float32)
        return b

    def update_priorities(self, idx, td_errors):
        """Sans objet pour le tirage uniforme (même interface que le replay priorisé)."""
        return None
