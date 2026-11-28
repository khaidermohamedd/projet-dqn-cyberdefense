"""Politiques de référence, toutes SANS MÉMOIRE (fonction de l'observation courante).

Chacune est une matrice Pi (|O|, |A|) avec Pi[o, a] = pi(a | o), donc elle induit
une stratégie f = O · Pi ∈ F_S et a une valeur exacte V^alpha(f).
"""
import numpy as np

from env.model import N_OBS
from env.params import N_HOSTS, N_ACTIONS, WAIT, ISOLATE, RESTORE, PATCH, action_of, H1, H2, H3, H4, H5

# Ordre de priorité quand plusieurs hôtes sont concernés : proximité de la base de données
PRIORITY = [H4, H2, H3, H1, H5]


def obs_codes(o: int):
    """Codes par hôte : 0 = rien, 1 = alerte, 2 = isolé."""
    return [(o // 3 ** k) % 3 for k in range(N_HOSTS)]


def _first(codes, value):
    for h in PRIORITY:
        if codes[h] == value:
            return h
    return None


def _table(rule):
    Pi = np.zeros((N_OBS, N_ACTIONS))
    for o in range(N_OBS):
        Pi[o] = rule(obs_codes(o))
    return Pi


def _onehot(a):
    v = np.zeros(N_ACTIONS)
    v[a] = 1.0
    return v


def random_policy():
    return np.full((N_OBS, N_ACTIONS), 1.0 / N_ACTIONS)


def restore_on_alert():
    """Restaurer l'hôte en alerte le plus prioritaire, sinon attendre."""
    def rule(c):
        h = _first(c, 1)
        if h is None:
            h = _first(c, 2)          # reconnecter un hôte isolé s'il y en a
        return _onehot(WAIT if h is None else action_of(RESTORE, h))
    return _table(rule)


def isolate_then_restore():
    """Si un hôte est isolé : le restaurer ; sinon isoler l'hôte en alerte ; sinon attendre."""
    def rule(c):
        h = _first(c, 2)
        if h is not None:
            return _onehot(action_of(RESTORE, h))
        h = _first(c, 1)
        return _onehot(WAIT if h is None else action_of(ISOLATE, h))
    return _table(rule)


def random_patch_restore(q: float = 0.3):
    """Alerte -> restaurer ; sinon patcher un hôte tiré au hasard avec probabilité q.

    Remplace le « patch tournant », qui exigerait un compteur (mémoire) et sortirait de F_S.
    """
    def rule(c):
        h = _first(c, 1)
        if h is None:
            h = _first(c, 2)
        if h is not None:
            return _onehot(action_of(RESTORE, h))
        v = np.zeros(N_ACTIONS)
        v[WAIT] = 1.0 - q
        for k in range(N_HOSTS):
            v[action_of(PATCH, k)] += q / N_HOSTS
        return v
    return _table(rule)


BASELINES = {
    "aleatoire": random_policy,
    "restaurer_sur_alerte": restore_on_alert,
    "isoler_puis_restaurer": isolate_then_restore,
    "patch_aleatoire_restaurer": random_patch_restore,
}
