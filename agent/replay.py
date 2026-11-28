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


class SumTree:
    """Arbre binaire de sommes : feuilles = priorités, nœud = somme de ses enfants.

    Permet de tirer un indice i avec probabilité p_i / sum_j p_j et de modifier une
    priorité en O(log N). Stockage dans un tableau : la racine est en 1, les enfants du
    nœud k sont 2k et 2k+1, les feuilles occupent [L, 2L) avec L = puissance de 2 >= N.
    """

    def __init__(self, capacity: int):
        self.n_leaves = 1
        while self.n_leaves < capacity:
            self.n_leaves *= 2
        self.tree = np.zeros(2 * self.n_leaves)

    @property
    def total(self) -> float:
        return float(self.tree[1])

    def get(self, idx):
        return self.tree[self.n_leaves + np.asarray(idx)]

    def set(self, idx, values):
        """Fixe les priorités des feuilles idx puis remonte les sommes jusqu'à la racine."""
        nodes = self.n_leaves + np.asarray(idx, dtype=np.int64)
        self.tree[nodes] = values
        nodes = np.unique(nodes // 2)
        while nodes[0] >= 1:
            self.tree[nodes] = self.tree[2 * nodes] + self.tree[2 * nodes + 1]
            if nodes[0] == 1:
                break
            nodes = np.unique(nodes // 2)

    def find(self, u):
        """Descend l'arbre pour chaque valeur u in [0, total) : renvoie les indices de feuille."""
        u = np.array(u, dtype=np.float64)
        k = np.ones_like(u, dtype=np.int64)
        while k[0] < self.n_leaves:
            left = 2 * k
            go_right = u >= self.tree[left]
            u = np.where(go_right, u - self.tree[left], u)
            k = left + go_right
        return k - self.n_leaves


class PrioritizedReplay(UniformReplay):
    """Replay priorisé proportionnel (Schaul, Quan, Antonoglou & Silver 2016).

        priorité   p_i = (|delta_i| + eps)^omega          (omega = 0 -> uniforme)
        tirage     P(i) = p_i / sum_j p_j                  (stratifié en B segments)
        poids      w_i = (N P(i))^(-beta) / max_j w_j      (correction du biais)

    Les nouvelles transitions reçoivent la plus grande priorité vue jusqu'ici, pour être
    rejouées au moins une fois. beta est recuit de beta0 à 1 au cours de l'entraînement
    (fait par la boucle d'entraînement) : la correction est complète à la fin.
    """

    def __init__(self, capacity: int, obs_dim: int, omega: float = 0.6, eps: float = 1e-6,
                 seed: int = 0):
        super().__init__(capacity, obs_dim, seed)
        self.omega, self.eps = omega, eps
        self.tree = SumTree(capacity)
        self.max_priority = 1.0          # en unités de p (déjà élevé à la puissance omega)

    def add(self, obs, action, reward, next_obs, done):
        i = super().add(obs, action, reward, next_obs, done)
        self.tree.set([i], [self.max_priority])
        return i

    def sample(self, batch_size: int, beta: float = 0.4):
        total = self.tree.total
        # tirage stratifié : un tirage uniforme dans chacun des B segments de [0, total)
        bounds = np.linspace(0.0, total, batch_size + 1)
        u = self.rng.uniform(bounds[:-1], bounds[1:])
        idx = np.minimum(self.tree.find(u), self.size - 1)
        probs = self.tree.get(idx) / total
        weights = (self.size * probs) ** (-beta)
        b = self._batch(idx)
        b["weights"] = (weights / weights.max()).astype(np.float32)
        return b

    def update_priorities(self, idx, td_errors):
        p = (np.abs(td_errors) + self.eps) ** self.omega
        self.tree.set(idx, p)
        self.max_priority = max(self.max_priority, float(p.max()))


def make_replay(cfg, obs_dim: int, seed: int = 0):
    if cfg.per:
        return PrioritizedReplay(cfg.buffer_size, obs_dim, cfg.omega, cfg.per_eps, seed)
    return UniformReplay(cfg.buffer_size, obs_dim, seed)


def beta_schedule(step: int, cfg) -> float:
    """beta croît linéairement de beta0 (début) à 1 (fin du budget de pas)."""
    return min(1.0, cfg.beta0 + (1.0 - cfg.beta0) * step / cfg.total_steps)
