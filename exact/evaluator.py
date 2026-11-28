"""Évaluateur exact d'un agent (contrat §7) :

    evaluate_exact(policy_table, q_table, model, alpha) -> {"J", "S", "overestimation", ...}

    J(f) = muᵀ V^alpha(f)
    S(f) = (J(f) - J_alé) / (J_oracle - J_alé)        0 = aléatoire, 1 = oracle (état complet)
    surestimation = E_{i~d(f), o~O(.|i)} [ max_a Q(o, a) - V^alpha_i(f) ]
        d(f) = occupation actualisée (1 - alpha) muᵀ (I - alpha P(f))^{-1}, état terminal exclu
"""
import numpy as np

from .policy_eval import evaluate, induced_strategy, discounted_occupancy
from .vi import value_iteration


class ExactEvaluator:
    def __init__(self, model, alpha=None):
        self.model = model
        self.alpha = model.alpha if alpha is None else alpha
        P, R = model.P, model.R
        self.V_oracle, self.policy_oracle, _ = value_iteration(P, R, self.alpha)
        self.J_oracle = float(model.mu @ self.V_oracle)
        f_rand = np.full((model.n_states, model.n_actions), 1.0 / model.n_actions)
        self.V_random = evaluate(P, R, f_rand, self.alpha)
        self.J_random = float(model.mu @ self.V_random)

    def score(self, J):
        return (J - self.J_random) / (self.J_oracle - self.J_random)

    def evaluate_obs_policy(self, pi, q_table=None):
        """pi : (n_obs,) actions gloutonnes ou (n_obs, |A|) politique randomisée."""
        m = self.model
        f = induced_strategy(m.O, pi, m.n_actions)
        V = evaluate(m.P, m.R, f, self.alpha)
        J = float(m.mu @ V)
        out = {"J": J, "S": float(self.score(J)), "V": V, "f": f}
        if q_table is not None:
            d = discounted_occupancy(m.P, f, m.mu, self.alpha)
            d[m.terminal] = 0.0
            d = d / d.sum()
            q_est = m.O @ np.asarray(q_table).max(axis=1)     # E_o[max_a Q(o,a) | i]
            out["overestimation"] = float(d @ (q_est - V))
        else:
            out["overestimation"] = float("nan")
        return out


_CACHE = {}


def evaluate_exact(policy_table, q_table, model, alpha=None):
    key = (id(model), alpha)
    if key not in _CACHE:
        _CACHE[key] = ExactEvaluator(model, alpha)
    r = _CACHE[key].evaluate_obs_policy(policy_table, q_table)
    return {"J": r["J"], "S": r["S"], "overestimation": r["overestimation"]}
