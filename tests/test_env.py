"""Tests de l'environnement (liste de vérification t1, t2, t11 du plan)."""
import numpy as np
import pytest
from scipy.stats import chisquare

from env import CyberDefenseEnv, build_model
from env.model import (N_STATES, N_OBS, TERMINAL, decode_state, encode_state,
                       post_action, obs_index)
from env.params import (EnvParams, N_ACTIONS, WAIT, X, C, V, H4, H5,
                        ISOLATE, RESTORE, action_of, decode_action)

PRM = EnvParams()


@pytest.fixture(scope="module")
def model():
    return build_model(PRM)


@pytest.fixture(scope="module")
def status_table():
    """(769, 5) statuts de chaque état ; -1 pour l'état terminal."""
    T = np.full((N_STATES, 5), -1)
    for i in range(TERMINAL):
        T[i] = decode_state(i)
    return T


def test_tailles(model):
    assert N_STATES == 769 and N_OBS == 243 and N_ACTIONS == 16
    assert model.R.shape == (769, 16) and model.O.shape == (769, 243)
    assert model.mu.sum() == 1.0 and model.mu[encode_state((V,) * 5)] == 1.0


def test_codage_etats_bijectif():
    for i in range(TERMINAL):
        assert encode_state(decode_state(i)) == i


def test_lignes_stochastiques(model):
    for a in range(N_ACTIONS):
        Pa = model.P[a].toarray()
        assert (Pa >= 0).all()
        np.testing.assert_allclose(Pa.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(model.O.sum(axis=1), 1.0, atol=1e-12)


def test_terminal_absorbant(model):
    for a in range(N_ACTIONS):
        assert model.P[a][TERMINAL, TERMINAL] == 1.0
        assert model.R[TERMINAL, a] == 0.0


def test_hote_isole_jamais_infecte(model, status_table):
    """Un hôte X le reste, sauf si l'action le restaure."""
    for a in range(N_ACTIONS):
        Pa = model.P[a].toarray()
        op, h = decode_action(a)
        for k in range(5):
            if op == RESTORE and h == k:
                continue
            src = status_table[:, k] == X
            leaves_X = (status_table[:, k] != X) & (np.arange(N_STATES) != TERMINAL)
            assert Pa[np.ix_(src, leaves_X)].sum() == 0.0


def test_hote_isole_n_infecte_jamais(model):
    """H5 n'a qu'un voisin (H4) : P(terminal) > 0 ssi H4 est C (et H5 non isolé) après l'action."""
    for i in range(TERMINAL):
        st = decode_state(i)
        for a in range(N_ACTIONS):
            post, _ = post_action(st, a, PRM)
            p_term = model.P[a][i, TERMINAL]
            if post[H4] == C and post[H5] != X:
                assert p_term > 0
            else:
                assert p_term == 0.0


def test_observation_isole_sans_alerte(model, status_table):
    for i in range(TERMINAL):
        for o in np.nonzero(model.O[i])[0]:
            vec = model.obs_vectors[o]
            np.testing.assert_array_equal(vec[5:], status_table[i] == X)
            assert not np.any(vec[:5] * vec[5:])        # isolé => pas d'alerte


def _chi2(observed, expected, n):
    exp = expected * n
    keep = exp >= 5
    obs_k = list(observed[keep]) + [observed[~keep].sum()]
    exp_k = list(exp[keep]) + [exp[~keep].sum()]
    if exp_k[-1] == 0:
        obs_k, exp_k = obs_k[:-1], exp_k[:-1]
    return chisquare(obs_k, exp_k).pvalue


CASES = [
    ((V, V, V, V, V), WAIT),
    ((C, V, V, V, V), WAIT),
    ((C, C, V, C, V), action_of(RESTORE, 0)),
    ((V, C, C, C, V), action_of(ISOLATE, H4)),
    ((C, 1, C, 1, 1), action_of(2, 0)),     # P = 1, patcher H1 sur un hôte compromis
]


@pytest.mark.parametrize("status,a", CASES)
def test_simulateur_conforme_au_modele(model, status, a):
    """Test du χ² sur les fréquences de transition + moyenne de la récompense."""
    n = 20_000
    env = CyberDefenseEnv(fpr=PRM.fpr, tpr=PRM.tpr)
    env.reset(seed=123)
    i = encode_state(status)
    counts = np.zeros(N_STATES)
    rewards = np.empty(n)
    for t in range(n):
        env.set_state(i)
        _, r, term, _, info = env.step(a)
        counts[info["state_index"]] += 1
        rewards[t] = r
    assert _chi2(counts, model.P[a][i].toarray().ravel(), n) > 1e-3
    se = rewards.std() / np.sqrt(n) + 1e-12
    assert abs(rewards.mean() - model.R[i, a]) < 5 * se + 1e-9


def test_observations_conformes_au_modele(model):
    n = 20_000
    env = CyberDefenseEnv(fpr=PRM.fpr, tpr=PRM.tpr)
    env.reset(seed=7)
    i = encode_state((C, V, X, C, V))
    counts = np.zeros(N_OBS)
    for _ in range(n):
        counts[obs_index(env.set_state(i))] += 1
    assert _chi2(counts, model.O[i], n) > 1e-3


def test_api_gymnasium():
    from gymnasium.utils.env_checker import check_env
    env = CyberDefenseEnv(seed=0)
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=0)
    assert obs.shape == (10,) and obs.dtype == np.float32 and "state_index" in info


def test_troncature_a_l_horizon():
    """Tout isoler puis attendre : rien ne peut être infecté -> troncature exacte à T = 100."""
    env = CyberDefenseEnv(seed=0)
    env.reset(seed=0)
    for t in range(1, 101):
        a = action_of(ISOLATE, t - 1) if t <= 5 else WAIT
        _, _, term, trunc, _ = env.step(a)
        assert not term
        assert trunc == (t == 100)


def test_determinisme():
    def run(seed):
        env = CyberDefenseEnv(seed=seed)
        obs, _ = env.reset()
        rng = np.random.default_rng(seed)
        traj = [obs.copy()]
        for _ in range(200):
            obs, r, term, trunc, info = env.step(int(rng.integers(N_ACTIONS)))
            traj.append((obs.copy(), r, info["state_index"]))
            if term or trunc:
                obs, _ = env.reset()
        return traj
    a, b = run(42), run(42)
    assert all(np.array_equal(x[0], y[0]) if isinstance(x, tuple) else np.array_equal(x, y)
               for x, y in zip(a, b))
    assert [x[1:] for x in a[1:]] == [y[1:] for y in b[1:]]
