"""Tests des méthodes exactes (liste de vérification t3, t4, t12 du plan)."""
from fractions import Fraction as Fr

import numpy as np
import pytest

from env import CyberDefenseEnv, build_model
from env.model import TERMINAL, obs_index
from env.params import EnvParams, ISOLATE, decode_action
from exact import (value_iteration, policy_iteration, lp_solve, evaluate,
                   q_from_V, induced_strategy, discounted_occupancy, ExactEvaluator, evaluate_exact)
from baselines.heuristics import BASELINES

ALPHA = 0.95

# ---------------------------------------------------------------- TD2 Ex 2 Q3 (alpha = 1/2)
# r = (1 2 ; 2 4) ; P1a1 = (1/2, 1/2), P1a2 = (2/5, 3/5), P2a1 = (1, 0), P2a2 = (0, 1)
TD_P = [np.array([[0.5, 0.5], [1.0, 0.0]]), np.array([[0.4, 0.6], [0.0, 1.0]])]
TD_R = np.array([[1.0, 2.0], [2.0, 4.0]])


def test_td2_ex2_q3_optimum():
    V_vi, f_vi, _ = value_iteration(TD_P, TD_R, 0.5, eps=1e-12)
    V_pi, f_pi, _, _ = policy_iteration(TD_P, TD_R, 0.5)
    V_lp, f_lp, _ = lp_solve(TD_P, TD_R, 0.5)
    for V, f in [(V_vi, f_vi), (V_pi, f_pi), (V_lp, f_lp)]:
        np.testing.assert_allclose(V, [float(Fr(11, 2)), 8.0], atol=1e-8)
        assert list(f) == [1, 1]                    # (a2, a2)


def test_td2_evaluation_a1a1():
    """V^{1/2}(a1, a1) = (12/5, 16/5), premier pas de Howard depuis (a1, a1)."""
    np.testing.assert_allclose(evaluate(TD_P, TD_R, np.array([0, 0]), 0.5), [2.4, 3.2], atol=1e-12)
    _, _, _, hist = policy_iteration(TD_P, TD_R, 0.5, f0=[0, 0])
    np.testing.assert_allclose(hist[0][1], [2.4, 3.2], atol=1e-12)


# ---------------------------------------------------------------- environnement
@pytest.fixture(scope="module")
def model():
    return build_model(EnvParams())


@pytest.fixture(scope="module")
def oracle(model):
    return value_iteration(model.P, model.R, ALPHA)


def test_vi_pi_lp_concordent(model, oracle):
    V_vi, f_vi, _ = oracle
    V_pi, f_pi, _, _ = policy_iteration(model.P, model.R, ALPHA)
    V_lp, _, _ = lp_solve(model.P, model.R, ALPHA)
    np.testing.assert_allclose(V_pi, V_vi, atol=1e-6)
    np.testing.assert_allclose(V_lp, V_vi, atol=1e-6)
    np.testing.assert_allclose(evaluate(model.P, model.R, f_vi, ALPHA), V_vi, atol=1e-6)


def test_bellman_optimalite(model, oracle):
    V, _, _ = oracle
    np.testing.assert_allclose(q_from_V(model.P, model.R, V, ALPHA).max(axis=1), V, atol=1e-8)


def test_oracle_utilise_isoler(oracle):
    """t12 : « isoler » n'est pas une action décorative."""
    _, pol, _ = oracle
    assert any(decode_action(pol[i])[0] == ISOLATE for i in range(TERMINAL))


def test_strategie_induite_et_occupation(model):
    for mk in BASELINES.values():
        f = induced_strategy(model.O, mk())
        np.testing.assert_allclose(f.sum(axis=1), 1.0, atol=1e-12)
        d = discounted_occupancy(model.P, f, model.mu, ALPHA)
        assert (d >= -1e-12).all() and abs(d.sum() - 1.0) < 1e-9


def test_score_normalise(model):
    ev = ExactEvaluator(model)
    assert ev.J_oracle > ev.J_random
    assert abs(ev.evaluate_obs_policy(BASELINES["aleatoire"]())["S"]) < 1e-12
    for name, mk in BASELINES.items():
        assert ev.evaluate_obs_policy(mk())["S"] <= 1.0 + 1e-9     # l'oracle est une borne sup.


def test_surestimation_q_constant(model):
    """Avec Q ≡ c, surestimation = c - E_d[V]."""
    pi = np.full(243, 15)                    # toujours attendre
    ev = ExactEvaluator(model)
    r = ev.evaluate_obs_policy(pi, q_table=np.full((243, 16), 3.0))
    d = discounted_occupancy(model.P, r["f"], model.mu, ALPHA)
    d[TERMINAL] = 0
    d /= d.sum()
    assert abs(r["overestimation"] - (3.0 - d @ r["V"])) < 1e-9
    out = evaluate_exact(pi, np.full((243, 16), 3.0), model)
    assert set(out) == {"J", "S", "overestimation"}


@pytest.mark.parametrize("name", ["restaurer_sur_alerte", "patch_aleatoire_restaurer"])
def test_exact_egal_monte_carlo(model, name):
    """t4 : V^alpha(f) exact dans l'IC Monte-Carlo (retours ACTUALISÉS, troncature à T = 100)."""
    Pi = BASELINES[name]()
    J = ExactEvaluator(model).evaluate_obs_policy(Pi)["J"]
    env = CyberDefenseEnv(fpr=0.15, tpr=0.90)
    rng = np.random.default_rng(0)
    n_ep, G = 1500, []
    for ep in range(n_ep):
        obs, _ = env.reset(seed=10_000 + ep)
        g, disc, done = 0.0, 1.0, False
        while not done:
            a = rng.choice(16, p=Pi[obs_index(obs)])
            obs, r, term, trunc, _ = env.step(a)
            g += disc * r
            disc *= ALPHA
            done = term or trunc
        G.append(g)
    G = np.array(G)
    se = G.std(ddof=1) / np.sqrt(n_ep)
    bias = ALPHA ** 100 * abs(J) * 2          # borne grossière du biais de troncature
    assert abs(G.mean() - J) < 4 * se + bias, (G.mean(), J, se)
