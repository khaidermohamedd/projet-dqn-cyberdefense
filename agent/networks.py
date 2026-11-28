"""Réseau Q : x (observation, 10 bits) -> Q(x, a) pour les 16 actions."""
import torch
from torch import nn


def mlp_torso(in_dim: int, hidden) -> nn.Sequential:
    """Couches cachées entièrement connectées avec ReLU."""
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """MLP standard (DQN de Mnih et al. 2015, version vectorielle) : une tête linéaire |A|."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        self.torso = mlp_torso(obs_dim, hidden)
        self.head = nn.Linear(hidden[-1], n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.torso(x))


class DuelingQNetwork(nn.Module):
    """Architecture dueling (Wang et al. 2016) : même torse, deux têtes.

        Q(x, a) = V(x) + ( A(x, a) - moyenne_a' A(x, a') )

    V(x) : valeur de l'observation (1 sortie) ; A(x, a) : avantage de chaque action.
    Soustraire la moyenne rend la décomposition identifiable (sinon V et A sont
    définis à une constante près). Les deux têtes sont linéaires sur le même torse que
    QNetwork : le nombre de paramètres est presque identique (+129), donc on compare
    l'ARCHITECTURE et non la capacité du réseau.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        self.torso = mlp_torso(obs_dim, hidden)
        self.value = nn.Linear(hidden[-1], 1)
        self.advantage = nn.Linear(hidden[-1], n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.torso(x)
        v, adv = self.value(h), self.advantage(h)
        return v + adv - adv.mean(dim=1, keepdim=True)


def build_q_network(obs_dim: int, n_actions: int, hidden=(128, 128), dueling: bool = False):
    cls = DuelingQNetwork if dueling else QNetwork
    return cls(obs_dim, n_actions, hidden)
