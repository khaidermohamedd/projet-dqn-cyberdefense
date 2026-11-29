"""Plafond des politiques sans mémoire (exact/memoryless.py)."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from exact import evaluate, value_iteration
from exact.memoryless import MemorylessProblem, coordinate_ascent, best_memoryless

ROOT = Path(__file__).resolve().parents[1]

# TD2 Ex 2 Q3 (alpha = 1/2) : optimum (a2, a2), V = (11/2, 8)
TD_P = [np.array([[0.5, 0.5], [1.0, 0.0]]), np.array([[0.4, 0.6], [0.0, 1.0]])]
TD_R = np.array([[1.0, 2.0], [2.0, 4.0]])


def random_pomdp(rng, n=6, n_obs=3, A=2):
    P = [rng.dirichlet(np.ones(n), size=n) for _ in range(A)]
    R = rng.normal(size=(n, A))
    O = rng.dirichlet(np.ones(n_obs), size=n)
    return P, R, O, np.full(n, 1.0 / n)


def test_J_egal_evaluation_du_cours():
    """J(π) = μᵀ (I − αP(f))⁻¹ R(f), avec f = O·Π : même valeur que policy_eval.evaluate."""
    P, R, O, mu = random_pomdp(np.random.default_rng(0))
    pb = MemorylessProblem(P, R, O, mu, 0.9)
    for pi in itertools.product(range(2), repeat=3):
        assert pb.J(pi) == pytest.approx(mu @ evaluate(P, R, pb.strategy(pi), 0.9), abs=1e-10)


def test_etat_complet_retrouve_l_optimum_du_td2():
    """O = identité : l'optimum local est l'optimum du PDM, (a2, a2) avec V = (11/2, 8)."""
    mu = np.array([0.5, 0.5])
    pb = MemorylessProblem(TD_P, TD_R, np.eye(2), mu, 0.5)
    pi, J, hist, local = coordinate_ascent(pb, [0, 0])
    assert local and list(pi) == [1, 1]
    assert J == pytest.approx(mu @ np.array([5.5, 8.0]), abs=1e-10)


def test_etat_complet_pdm_aleatoire():
    rng = np.random.default_rng(1)
    P, R, _, mu = random_pomdp(rng, n=8, A=3)
    V, f, _ = value_iteration(P, R, 0.9, eps=1e-12)
    pb = MemorylessProblem(P, R, np.eye(8), mu, 0.9)
    pi, J, _, local = coordinate_ascent(pb, np.zeros(8, dtype=int))
    assert local and J == pytest.approx(mu @ V, abs=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_optimum_local_et_borne_inferieure(seed):
    """Sur un petit POMDP : J monotone, aucun changement d'une observation n'améliore, et J ≤ max exhaustif."""
    P, R, O, mu = random_pomdp(np.random.default_rng(seed))
    pb = MemorylessProblem(P, R, O, mu, 0.9)
    pi, J, hist, local = coordinate_ascent(pb, [0, 0, 0])
    assert local and all(b >= a for a, b in zip(hist, hist[1:]))
    for o, a in itertools.product(range(3), range(2)):
        q = pi.copy(); q[o] = a
        assert pb.J(q) <= J + 1e-10
    brute = max(pb.J(p) for p in itertools.product(range(2), repeat=3))
    assert J <= brute + 1e-12
    _, runs = best_memoryless(pb, {f"p{k}": p for k, p in enumerate(itertools.product(range(2), repeat=3))})
    assert max(r[1] for r in runs.values()) == pytest.approx(brute, abs=1e-12)   # tous les départs : global


def test_departs_identiques_faits_une_fois():
    P, R, O, mu = random_pomdp(np.random.default_rng(0))
    _, runs = best_memoryless(MemorylessProblem(P, R, O, mu, 0.9), {"a": [0, 1, 0], "b": [0, 1, 0]})
    assert list(runs) == ["a"]


@pytest.mark.parametrize("fpr, S", [(0.05, 0.8429), (0.15, 0.7205), (0.30, 0.6256)])
def test_politiques_du_plafond_versionnees(fpr, S):
    """Les politiques écrites par `python -m exact.memoryless` redonnent les S publiés (évaluateur des agents)."""
    from env import build_model
    from env.params import EnvParams
    from exact import ExactEvaluator
    path = ROOT / "results" / "analysis" / f"plafond_pi_fpr{fpr:.2f}.npy"
    if not path.exists():
        pytest.skip("lancer d'abord python -m exact.memoryless --out results/analysis/plafond_sans_memoire.csv")
    ev = ExactEvaluator(build_model(EnvParams(fpr=fpr)))
    assert ev.evaluate_obs_policy(np.load(path))["S"] == pytest.approx(S, abs=5e-5)
