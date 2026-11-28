"""Programmation linéaire (contrôle supplémentaire, HORS COURS).

Primal :  min  cᵀV   s.c.  V_i >= r_ia + alpha sum_j P_iaj V_j   pour tout (i, a),  c > 0
Dual   :  max  sum r_ia x_ia   s.c.  sum_a x_ja - alpha sum_{i,a} P_iaj x_ia = c_j,  x >= 0
x_ia = mesure d'occupation actualisée ; la stratégie optimale choisit a avec x_ia > 0.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def lp_solve(P, R, alpha, c=None):
    n, A = R.shape
    c = np.full(n, 1.0 / n) if c is None else np.asarray(c, float)
    I = sp.identity(n, format="csr")
    blocks = [-(I - alpha * sp.csr_matrix(P[a])) for a in range(A)]
    A_ub = sp.vstack(blocks, format="csr")              # ligne a*n + i
    b_ub = -np.concatenate([R[:, a] for a in range(A)])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * n, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    V = res.x
    x = -res.ineqlin.marginals.reshape(A, n).T          # (n, A), >= 0
    policy = x.argmax(axis=1)
    return V, policy, x
