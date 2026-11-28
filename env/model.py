"""PDM explicite (E, A, P, R) + modèle d'observation O + loi initiale mu.

Ce module contient la SEULE définition de la dynamique : le simulateur
(cyber_env.py) appelle les mêmes fonctions `post_action` et `host_next_dists`,
donc le simulateur et le modèle exact ne peuvent pas diverger.

Codage des états (|E| = 4^4 * 3 + 1 = 769) :
    statuts H1..H4 dans {V, P, C, X} = {0, 1, 2, 3}
    statut  H5     dans {V, P, X}    (H5 compromis = état terminal)
    i = s1 + 4 s2 + 16 s3 + 64 s4 + 256 m(s5),  m(V)=0, m(P)=1, m(X)=2
    i = 768 : état terminal absorbant (base de données compromise)

Codage des observations (|O| = 3^5 = 243 observations atteignables) :
    par hôte, code 0 = (pas d'alerte, connecté), 1 = (alerte, connecté), 2 = (isolé)
    o = sum_k code_k 3^k ; vecteur observé : [alerte_1..5, isolé_1..5] (float32[10])
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from .params import (EnvParams, N_HOSTS, N_ACTIONS, NEIGHBORS, V, P, C, X,
                     ISOLATE, RESTORE, PATCH, decode_action)

N_STATES = 4 ** 4 * 3 + 1          # 769
TERMINAL = N_STATES - 1            # 768
N_OBS = 3 ** N_HOSTS               # 243
OBS_DIM = 2 * N_HOSTS              # 10

_H5_TO_M = {V: 0, P: 1, X: 2}
_M_TO_H5 = {0: V, 1: P, 2: X}


# ---------------------------------------------------------------- états
def encode_state(status) -> int:
    """Tuple de 5 statuts -> indice d'état (H5 ne doit pas être C)."""
    s = status
    return s[0] + 4 * s[1] + 16 * s[2] + 64 * s[3] + 256 * _H5_TO_M[s[4]]


def decode_state(i: int):
    """Indice d'état -> tuple de 5 statuts (None pour l'état terminal)."""
    if i == TERMINAL:
        return None
    m, r = divmod(i, 256)
    return (r % 4, (r // 4) % 4, (r // 16) % 4, r // 64, _M_TO_H5[m])


INITIAL_STATUS = (V, V, V, V, V)


# ---------------------------------------------------------------- dynamique (partagée)
def post_action(status, a: int, prm: EnvParams):
    """Effet déterministe de l'action. Renvoie (statuts après action, coût de l'action)."""
    s = list(status)
    op, h = decode_action(a)
    cost = 0.0
    if op == ISOLATE:
        s[h] = X
    elif op == RESTORE:
        cost = prm.cost_restore
        if s[h] in (C, X):
            s[h] = V
    elif op == PATCH:
        cost = prm.cost_patch
        if s[h] == V:
            s[h] = P
    return tuple(s), cost


def state_cost(post, prm: EnvParams) -> float:
    """Coût par pas évalué sur les statuts après action (avant propagation)."""
    c = 0.0
    for k in range(4):
        if post[k] == C:
            c += prm.cost_compromised[k]
    c += prm.cost_isolated * sum(1 for x in post if x == X)
    return c


def host_next_dists(post, prm: EnvParams) -> np.ndarray:
    """Loi du statut suivant de chaque hôte, sachant les statuts après action.

    Renvoie un tableau (5, 4) : ligne k = loi sur {V, P, C, X} du statut suivant de
    l'hôte k. Les hôtes évoluent indépendamment sachant `post` (propagation synchrone :
    seuls les hôtes C après l'action infectent ce pas-ci).
      X : reste X (ni infecté, n'infecte pas)       C : reste C (pas de guérison seule)
      V : infecté avec q = 1 - prod(1 - p_source)
      P : infecté avec q' = 1 - prod(1 - kappa p_source), sinon expire (P->V) avec p_dec
    """
    ext = prm.external_pressure()
    D = np.zeros((N_HOSTS, 4))
    for k in range(N_HOSTS):
        sk = post[k]
        if sk in (X, C):
            D[k, sk] = 1.0
            continue
        srcs = [ext[k]] + [prm.p_inf for j in NEIGHBORS[k] if post[j] == C]
        factor = 1.0 if sk == V else prm.kappa
        q = 1.0 - np.prod([1.0 - factor * p for p in srcs])
        if sk == V:
            D[k, V], D[k, C] = 1.0 - q, q
        else:
            D[k, C] = q
            D[k, V] = (1.0 - q) * prm.p_dec
            D[k, P] = (1.0 - q) * (1.0 - prm.p_dec)
    return D


def obs_codes_dist(status, prm: EnvParams) -> np.ndarray:
    """Loi (5, 3) des codes d'observation par hôte pour un état non terminal."""
    Q = np.zeros((N_HOSTS, 3))
    for k, sk in enumerate(status):
        if sk == X:
            Q[k, 2] = 1.0
        elif sk == C:
            Q[k, 1], Q[k, 0] = prm.tpr, 1.0 - prm.tpr
        else:
            Q[k, 1], Q[k, 0] = prm.fpr, 1.0 - prm.fpr
    return Q


def obs_index_from_codes(codes) -> int:
    return int(sum(int(c) * 3 ** k for k, c in enumerate(codes)))


def obs_vector_from_codes(codes) -> np.ndarray:
    codes = np.asarray(codes)
    return np.concatenate([(codes == 1), (codes == 2)]).astype(np.float32)


def obs_index(obs_vec) -> int:
    """Vecteur observé float32[10] -> indice d'observation dans [0, 243)."""
    alert = np.asarray(obs_vec[:N_HOSTS]) > 0.5
    iso = np.asarray(obs_vec[N_HOSTS:]) > 0.5
    codes = np.where(iso, 2, np.where(alert, 1, 0))
    return obs_index_from_codes(codes)


def _outer(rows):
    """Produit tensoriel des lignes, hôte 0 = indice le plus rapide."""
    t = rows[-1]
    for r in rows[-2::-1]:
        t = np.multiply.outer(t, r)
    return t.ravel()


# Correspondance « vecteur produit 4^5 » -> indice d'état (H5 = C -> terminal)
_FULL_TO_STATE = np.empty(4 ** 5, dtype=np.int64)
for _f in range(4 ** 5):
    _r, _s5 = _f % 256, _f // 256
    _FULL_TO_STATE[_f] = TERMINAL if _s5 == C else _r + 256 * _H5_TO_M[_s5]


# ---------------------------------------------------------------- modèle complet
@dataclass
class MDPModel:
    params: EnvParams
    P: list            # P[a] : csr_matrix (|E|, |E|), lignes stochastiques
    R: np.ndarray      # R[i, a] = r_ia, récompense espérée d'un pas
    O: np.ndarray      # O[i, o] = O(o | i), (|E|, |O|)
    mu: np.ndarray     # loi initiale (masse en « tous V »)
    obs_vectors: np.ndarray   # (|O|, 10) : vecteur observé de chaque indice o

    n_states: int = N_STATES
    n_actions: int = N_ACTIONS
    n_obs: int = N_OBS
    terminal: int = TERMINAL

    def obs_prob(self, i: int) -> np.ndarray:
        return self.O[i]

    @property
    def alpha(self):
        return self.params.alpha


@lru_cache(maxsize=8)
def _build_PR(prm_dyn: EnvParams):
    rows = {a: [] for a in range(N_ACTIONS)}
    R = np.zeros((N_STATES, N_ACTIONS))
    for i in range(N_STATES - 1):
        st = decode_state(i)
        for a in range(N_ACTIONS):
            post, c_act = post_action(st, a, prm_dyn)
            D = host_next_dists(post, prm_dyn)
            full = _outer(list(D))
            nxt = np.bincount(_FULL_TO_STATE, weights=full, minlength=N_STATES)
            p_db = full[_FULL_TO_STATE == TERMINAL].sum()
            R[i, a] = -(c_act + state_cost(post, prm_dyn) + prm_dyn.cost_db * p_db)
            rows[a].append(nxt)
    P = []
    for a in range(N_ACTIONS):
        M = np.vstack(rows[a] + [np.eye(N_STATES)[TERMINAL]])   # terminal absorbant, r = 0
        M[np.abs(M) < 1e-15] = 0.0
        P.append(sp.csr_matrix(M))
    return P, R


def build_model(prm: EnvParams = EnvParams()) -> MDPModel:
    # P et R ne dépendent pas de (tpr, fpr) : on les met en cache sans ces champs
    from dataclasses import replace
    P, R = _build_PR(replace(prm, tpr=0.0, fpr=0.0))
    O = np.zeros((N_STATES, N_OBS))
    for i in range(N_STATES - 1):
        O[i] = _outer(list(obs_codes_dist(decode_state(i), prm)))
    O[TERMINAL, 0] = 1.0
    mu = np.zeros(N_STATES)
    mu[encode_state(INITIAL_STATUS)] = 1.0
    obs_vectors = np.array([obs_vector_from_codes([(o // 3 ** k) % 3 for k in range(N_HOSTS)])
                            for o in range(N_OBS)])
    return MDPModel(prm, P, R, O, mu, obs_vectors)
