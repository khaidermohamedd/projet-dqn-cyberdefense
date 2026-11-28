"""Configuration d'un entraînement DQN.

Règle de l'énoncé : les 8 configurations du plan 2³ partagent EXACTEMENT les mêmes
hyperparamètres ; seules les trois options `double`, `dueling`, `per` changent.
Le jeu commun est choisi par le pilote du Jour 6 (DQN de base uniquement), puis figé
dans `configs/base.json` (tag protocol-v1).

Notation du cours : alpha = facteur d'actualisation (le « gamma » des articles DQN).
Le taux d'apprentissage est noté eta, l'exposant de priorité du PER omega
(pour ne pas confondre avec alpha), l'exposant d'importance beta.
"""
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

FLAGS = ("double", "dueling", "per")


@dataclass(frozen=True)
class DQNConfig:
    # ---- les 3 options du plan factoriel 2³ (seules différences autorisées)
    double: bool = False
    dueling: bool = False
    per: bool = False

    # ---- environnement
    fpr: float = 0.15                   # taux de fausses alertes (axe de la variation)
    tpr: float = 0.90                   # taux de vraies détections (fixe)

    # ---- réseau et optimisation
    hidden: tuple = (128, 128)          # couches cachées du MLP
    eta: float = 2.5e-4                 # taux d'apprentissage (Adam), choisi par le pilote
    batch_size: int = 64
    grad_clip: float = 10.0             # norme max du gradient
    alpha: float = 0.95                 # actualisation (doit être égal à celui du PDM)

    # ---- mémoire de rejeu
    buffer_size: int = 50_000
    learning_starts: int = 1_000        # pas de remplissage avant la 1re mise à jour
    train_freq: int = 1                 # une mise à jour tous les train_freq pas

    # ---- réseau cible
    target_update: int = 1_000          # copie en ligne -> cible tous les N pas

    # ---- exploration epsilon-greedy (décroissance linéaire)
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 50_000

    # ---- replay priorisé (utilisés seulement si per=True)
    omega: float = 0.6                  # exposant de priorité (alpha chez Schaul et al.)
    beta0: float = 0.4                  # exposant d'importance initial, recuit jusqu'à 1
    per_eps: float = 1e-6               # évite une priorité nulle

    # ---- budget et évaluation
    total_steps: int = 150_000
    eval_every: int = 5_000             # évaluation exacte de la politique gloutonne
    mc_episodes: int = 100              # épisodes Monte-Carlo finaux (env d'évaluation séparé)

    # ---- graine de l'entraînement
    seed: int = 0

    # ------------------------------------------------------------ outils
    @property
    def name(self) -> str:
        """Nom lisible de la configuration : base, double, double+dueling, ..."""
        on = [f for f in FLAGS if getattr(self, f)]
        return "+".join(on) if on else "base"

    def hyperparams(self) -> dict:
        """Tous les champs sauf les 3 options, la graine et le bruit d'alerte."""
        skip = set(FLAGS) | {"seed", "fpr"}
        return {k: v for k, v in asdict(self).items() if k not in skip}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        d["name"] = self.name
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DQNConfig":
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        if "hidden" in d:
            d["hidden"] = tuple(d["hidden"])
        return cls(**d)

    @classmethod
    def load(cls, path) -> "DQNConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def with_(self, **kw) -> "DQNConfig":
        return replace(self, **kw)
