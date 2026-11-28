"""Paramètres de l'environnement de cyberdéfense (propositions initiales).

Toutes les valeurs sont calibrées au Jour 5, AVANT tout réglage de l'agent,
puis figées (tag protocol-v1). Notation du cours : alpha = actualisation.
"""
from dataclasses import dataclass, field

# ---- Hôtes (indices 0..4) ----
H1, H2, H3, H4, H5 = range(5)
HOST_NAMES = ["H1 serveur web", "H2 poste", "H3 poste", "H4 fichiers", "H5 base de données"]
N_HOSTS = 5

# Graphe non orienté : H1-H2, H1-H3, H2-H3, H2-H4, H3-H4, H4-H5
EDGES = [(H1, H2), (H1, H3), (H2, H3), (H2, H4), (H3, H4), (H4, H5)]
NEIGHBORS = {k: sorted({b for a, b in EDGES if a == k} | {a for a, b in EDGES if b == k})
             for k in range(N_HOSTS)}

# ---- Statuts d'un hôte ----
V, P, C, X = 0, 1, 2, 3          # vulnérable-sain, patché-sain, compromis, isolé
STATUS_NAMES = "VPCX"

# ---- Actions : a = 3*i + op, op in {0 isoler, 1 restaurer, 2 patcher} ; 15 = attendre ----
ISOLATE, RESTORE, PATCH = 0, 1, 2
OP_NAMES = ["isoler", "restaurer", "patcher"]
WAIT = 3 * N_HOSTS                 # = 15
N_ACTIONS = 3 * N_HOSTS + 1        # = 16


def action_of(op: int, host: int) -> int:
    return 3 * host + op


def decode_action(a: int):
    """Renvoie (op, hôte) ou (None, None) pour attendre."""
    if a == WAIT:
        return None, None
    return a % 3, a // 3


def action_name(a: int) -> str:
    op, h = decode_action(a)
    return "attendre" if op is None else f"{OP_NAMES[op]} H{h + 1}"


@dataclass(frozen=True)
class EnvParams:
    # Propagation
    p_inf: float = 0.15            # un hôte C non isolé infecte un voisin V
    kappa: float = 0.20            # facteur de réduction pour un voisin P (p_inf * kappa)
    p_dec: float = 0.05            # expiration du patch P -> V
    p_ext: float = 0.10            # Internet -> H1
    p_phish: float = 0.05          # hameçonnage -> H2 et H3
    # Observation (IDS)
    tpr: float = 0.90
    fpr: float = 0.15              # axe de la variation : {0.05, 0.15, 0.30}
    # Récompenses (coûts négatifs)
    cost_compromised: tuple = (1.0, 1.0, 1.0, 2.0)   # par pas, H1..H4 (H4 : -2)
    cost_isolated: float = 0.5     # par hôte isolé et par pas
    cost_restore: float = 1.0
    cost_patch: float = 0.2
    cost_db: float = 20.0          # H5 compromis : -20 et état terminal
    # Horizon et actualisation
    horizon: int = 100             # troncature (fin artificielle)
    alpha: float = 0.95            # actualisation (gamma des articles DQN)

    def external_pressure(self):
        """Probabilité d'infection externe par hôte (avant le facteur kappa)."""
        ext = [0.0] * N_HOSTS
        ext[H1] = self.p_ext
        ext[H2] = self.p_phish
        ext[H3] = self.p_phish
        return ext
