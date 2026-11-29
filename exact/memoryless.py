"""Plafond des politiques sans mémoire : meilleure politique déterministe π : O → A trouvée par
montée par coordonnées, avec l'évaluation exacte du cours (analyse exploratoire, hors protocole).

    python -m exact.memoryless --out results/analysis/plafond_sans_memoire.csv

Une politique sans mémoire π induit la stratégie f = O·Π ∈ F_S, f(i, a) = Σ_o O(o|i) 1[π(o) = a],
et J(π) = μᵀ V^α(f) avec V^α(f) = (I − αP(f))⁻¹ R(f) (voir policy_eval.py).

Montée par coordonnées : pour chaque observation o, dans l'ordre 0, 1, …, |O| − 1, on essaie les
|A| actions et on garde celle qui donne le plus grand J (amélioration stricte de plus de `tol`).
On recommence tant qu'un balayage complet change quelque chose. À l'arrêt, aucune modification
d'une seule observation n'améliore J : c'est un optimum LOCAL. Le J trouvé est donc une BORNE
INFÉRIEURE du meilleur J des politiques déterministes sans mémoire (le problème global est
difficile : il n'y a pas d'équation de Bellman sur les observations).

Remarque : quand O est l'identité (état complet), un changement sur une seule observation est un
pas de Howard restreint à un état ; l'optimum local est alors l'optimum global du PDM (test).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


class MemorylessProblem:
    """PDM (P, R, μ, α) observé à travers O (|E| × |O|) ; évaluation exacte et creuse de J(π)."""

    def __init__(self, P, R, O, mu, alpha):
        self.P = [sp.csr_matrix(p) for p in P]
        self.R = np.asarray(R, dtype=float)
        self.O = O.toarray() if sp.issparse(O) else np.asarray(O, dtype=float)
        self.mu = np.asarray(mu, dtype=float)
        self.alpha = float(alpha)
        self.n_states, self.n_actions = self.R.shape
        self.n_obs = self.O.shape[1]
        self._I = sp.identity(self.n_states, format="csc")
        self.n_evals = 0

    def strategy(self, pi):
        """f = O·Π pour π déterministe (vecteur d'actions de longueur |O|)."""
        return self.O @ np.eye(self.n_actions)[np.asarray(pi, dtype=int)]

    def J(self, pi):
        f = self.strategy(pi)
        Pf = sum(sp.diags(f[:, a]) @ self.P[a] for a in range(self.n_actions) if f[:, a].any())
        V = splu((self._I - self.alpha * Pf).tocsc()).solve((f * self.R).sum(axis=1))
        self.n_evals += 1
        return float(self.mu @ V)


def coordinate_ascent(problem: MemorylessProblem, pi0, max_sweeps=50, tol=1e-10):
    """Montée par coordonnées depuis π0. Renvoie (π, J, historique des J par balayage, optimum_local)."""
    pi = np.asarray(pi0, dtype=int).copy()
    J = problem.J(pi)
    history = [J]
    for _ in range(max_sweeps):
        improved = False
        for o in range(problem.n_obs):
            cur = pi[o]
            for a in range(problem.n_actions):
                if a == cur:
                    continue
                pi[o] = a
                Ja = problem.J(pi)
                if Ja > J + tol:
                    J, cur, improved = Ja, a, True
            pi[o] = cur
        history.append(J)
        if not improved:
            return pi, J, history, True
    return pi, J, history, False


def best_memoryless(problem: MemorylessProblem, starts: dict, **kw):
    """Montée depuis chaque départ (les départs identiques ne sont faits qu'une fois) ; garde le meilleur."""
    runs, seen = {}, []
    for name, pi0 in starts.items():
        pi0 = np.asarray(pi0, dtype=int)
        if any(np.array_equal(pi0, s) for s in seen):
            continue
        seen.append(pi0)
        runs[name] = coordinate_ascent(problem, pi0, **kw)
    best = max(runs, key=lambda k: runs[k][1])
    return best, runs


def default_starts(model, evaluator):
    """Départs utilisés pour le projet : heuristique « restaurer si alerte » et projection de l'oracle.

    Projection de l'oracle : π(o) = argmax_a Σ_i d*(i) O(o|i) Q*(i, a), d* = occupation actualisée
    de l'oracle (on prend, pour chaque observation, l'action la meilleure en moyenne sur les états
    qui la produisent). Le mode de « patch aléatoire + restaurer » (attendre sans alerte) est le
    même tableau que « restaurer si alerte » : il est ignoré par best_memoryless.
    """
    from baselines.heuristics import BASELINES
    from .policy_eval import q_from_V, discounted_occupancy

    O = np.asarray(model.O)
    Q = q_from_V(model.P, model.R, evaluator.V_oracle, evaluator.alpha)
    d = discounted_occupancy(model.P, np.eye(model.n_actions)[evaluator.policy_oracle], model.mu, evaluator.alpha)
    return {"restaurer_sur_alerte": BASELINES["restaurer_sur_alerte"]().argmax(axis=1),
            "patch_aleatoire_restaurer (mode)": BASELINES["patch_aleatoire_restaurer"]().argmax(axis=1),
            "projection_oracle": ((d[:, None] * O).T @ Q).argmax(axis=1)}


def ceiling(fpr: float, **kw) -> dict:
    """Plafond sans mémoire (borne inférieure) pour un taux de fausses alertes donné."""
    from env import build_model
    from env.params import EnvParams
    from .evaluator import ExactEvaluator

    model = build_model(EnvParams(fpr=fpr))
    ev = ExactEvaluator(model)
    pb = MemorylessProblem(model.P, model.R, model.O, model.mu, model.alpha)
    best, runs = best_memoryless(pb, default_starts(model, ev), **kw)
    pi, J, hist, local = runs[best]
    check = ev.evaluate_obs_policy(pi)                         # même chiffre avec l'évaluateur des agents
    return {"fpr": fpr, "J": J, "S": float(ev.score(J)), "S_evaluateur": check["S"],
            "J_oracle": ev.J_oracle, "J_aleatoire": ev.J_random, "depart": best,
            "optimum_local": local, "balayages": len(hist) - 1, "evaluations": pb.n_evals,
            "departs": {k: (float(ev.score(r[1])), float(ev.score(r[2][0]))) for k, r in runs.items()},
            "pi": pi}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fpr", type=float, nargs="+", default=[0.05, 0.15, 0.30])
    ap.add_argument("--out", type=Path, help="CSV de sortie ; les politiques sont écrites à côté (.npy)")
    a = ap.parse_args(argv)
    rows = []
    for fpr in a.fpr:
        r = ceiling(fpr)
        for k, (s_end, s_start) in r["departs"].items():
            print(f"[FPR {fpr:.2f}] départ {k} : S {s_start:.4f} -> {s_end:.4f}")
        print(f"[FPR {fpr:.2f}] plafond sans mémoire S >= {r['S']:.4f} (J = {r['J']:.3f}, évaluateur : "
              f"{r['S_evaluateur']:.4f}) ; départ {r['depart']}, {r['balayages']} balayages, "
              f"optimum local : {'oui' if r['optimum_local'] else 'NON'}\n", flush=True)
        rows.append(r)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            np.save(a.out.parent / f"plafond_pi_fpr{fpr:.2f}.npy", r["pi"])
    if a.out:
        keys = ["fpr", "J", "S", "S_evaluateur", "J_oracle", "J_aleatoire", "depart", "optimum_local",
                "balayages", "evaluations"]
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows({k: r[k] for k in keys} for r in rows)
        print(f"Tableau écrit dans {a.out}")


if __name__ == "__main__":
    main()
