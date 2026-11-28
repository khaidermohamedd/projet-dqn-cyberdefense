"""Itération sur les politiques (algorithme de Howard, critère actualisé).

  1. Évaluation : V = V^alpha(f) = (I - alpha P(f))^{-1} R(f)
  2. Amélioration : pour chaque i, A*(i) = argmax_a { r_ia + alpha sum_j P_iaj V_j }
     on ne change l'action de i que si une action est STRICTEMENT meilleure
     (règle du cours, garantit l'arrêt) ;
  3. Arrêt quand f ne change plus : f est optimale.
"""
import numpy as np

from .policy_eval import evaluate, q_from_V


def policy_iteration(P, R, alpha, f0=None, tol=1e-10, max_iter=1000):
    n, A = R.shape
    f = np.zeros(n, dtype=int) if f0 is None else np.asarray(f0, dtype=int).copy()
    history = []
    for it in range(1, max_iter + 1):
        V = evaluate(P, R, f, alpha)
        history.append((f.copy(), V.copy()))
        Q = q_from_V(P, R, V, alpha)
        best = Q.argmax(axis=1)
        improve = Q[np.arange(n), best] > Q[np.arange(n), f] + tol
        if not improve.any():
            return V, f, it, history
        f = np.where(improve, best, f)
    raise RuntimeError("itération sur les politiques : pas de convergence")
