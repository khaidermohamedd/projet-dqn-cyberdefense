"""Itération sur les valeurs (équation d'optimalité de Bellman, critère actualisé).

    V_{n+1}(i) = max_a { r_ia + alpha sum_j P_iaj V_n(j) }

Arrêt : ||V_{n+1} - V_n||_inf < eps (1 - alpha) / (2 alpha)  =>  la stratégie
gloutonne est eps-optimale (contraction de rapport alpha).
"""
import numpy as np

from .policy_eval import q_from_V


def value_iteration(P, R, alpha, eps=1e-10, V0=None, max_iter=100_000):
    n = R.shape[0]
    V = np.zeros(n) if V0 is None else np.asarray(V0, float).copy()
    thr = eps * (1 - alpha) / (2 * alpha)
    for it in range(1, max_iter + 1):
        Q = q_from_V(P, R, V, alpha)
        V_new = Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < thr:
            V = V_new
            break
        V = V_new
    Q = q_from_V(P, R, V, alpha)
    policy = Q.argmax(axis=1)
    return V, policy, it
