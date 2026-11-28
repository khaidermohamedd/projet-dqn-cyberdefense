"""Évaluation exacte d'une stratégie stationnaire (notation du cours).

    f ∈ F_S : f[i, a] = probabilité de choisir a dans l'état i
    P(f) = sum_a diag(f[:, a]) P[a]        R(f)_i = sum_a f(i, a) r_ia
    V^alpha(f) = (I - alpha P(f))^{-1} R(f)

Une politique sans mémoire fondée sur les observations pi(o) induit
    f(i, a) = sum_o O(o | i) · pi(a | o)
donc la boucle « état caché -> alerte -> action -> état suivant » est une chaîne
de Markov sur E de matrice P(f), évaluée exactement.
"""
import numpy as np


def _dense(M):
    return M.toarray() if hasattr(M, "toarray") else np.asarray(M, dtype=float)


def P_of_f(P, f):
    n = f.shape[0]
    Pf = np.zeros((n, n))
    for a in range(f.shape[1]):
        if np.any(f[:, a]):
            Pa = P[a]
            Pf += (Pa.multiply(f[:, [a]]).toarray() if hasattr(Pa, "multiply")
                   else f[:, [a]] * np.asarray(Pa))
    return Pf


def R_of_f(R, f):
    return (f * R).sum(axis=1)


def evaluate(P, R, f, alpha):
    """V^alpha(f) = (I - alpha P(f))^{-1} R(f)."""
    f = as_strategy(f, R.shape[1])
    n = f.shape[0]
    return np.linalg.solve(np.eye(n) - alpha * P_of_f(P, f), R_of_f(R, f))


def as_strategy(f, n_actions):
    """Accepte une stratégie déterministe (vecteur d'actions) ou randomisée (matrice)."""
    f = np.asarray(f)
    if f.ndim == 1:
        F = np.zeros((f.shape[0], n_actions))
        F[np.arange(f.shape[0]), f.astype(int)] = 1.0
        return F
    return f.astype(float)


def q_from_V(P, R, V, alpha):
    """Q(i, a) = r_ia + alpha sum_j P_iaj V_j."""
    return R + alpha * np.column_stack([P[a] @ V for a in range(R.shape[1])])


def induced_strategy(O, pi, n_actions=16):
    """f = O · Pi : stratégie sur les états induite par une politique sur les observations.

    pi : (n_obs,) actions gloutonnes, ou (n_obs, |A|) politique randomisée.
    """
    return O @ as_strategy(pi, n_actions)


def discounted_occupancy(P, f, mu, alpha):
    """d(f)ᵀ = (1 - alpha) muᵀ (I - alpha P(f))^{-1}  (somme = 1)."""
    n = f.shape[0]
    A = np.eye(n) - alpha * P_of_f(P, f)
    return (1 - alpha) * np.linalg.solve(A.T, mu)
