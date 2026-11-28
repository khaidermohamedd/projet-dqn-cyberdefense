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


def build_q_network(obs_dim: int, n_actions: int, hidden=(128, 128), dueling: bool = False):
    if dueling:
        raise NotImplementedError("tête dueling : ajoutée à l'étape suivante")
    return QNetwork(obs_dim, n_actions, hidden)
