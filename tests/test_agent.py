"""Tests de l'agent DQN (liste de vérification t5–t9 et t11 du plan)."""
import numpy as np
import pytest
import torch

from agent.config import DQNConfig, FLAGS
from agent.dqn import DQNAgent, linear_epsilon, td_target, weighted_huber
from agent.replay import UniformReplay
from agent.seeding import split_seed, eval_seeds, TEST_SEEDS, PILOT_SEEDS


# ---------------------------------------------------------------- configuration
def test_nom_des_configurations():
    assert DQNConfig().name == "base"
    assert DQNConfig(double=True, per=True).name == "double+per"
    assert DQNConfig(double=True, dueling=True, per=True).name == "double+dueling+per"


def test_config_aller_retour_dict():
    c = DQNConfig(double=True, hidden=(64, 32), seed=3)
    assert DQNConfig.from_dict(c.to_dict()) == c


# ---------------------------------------------------------------- graines
def test_sous_graines_separees_et_reproductibles():
    a, b = split_seed(0), split_seed(0)
    assert a == b                                        # reproductible
    assert len({a["env"], a["agent"], a["replay"]}) == 3  # trois flux différents
    assert split_seed(1) != a


def test_graines_evaluation_disjointes_de_l_entrainement():
    ev = set(eval_seeds(100))
    assert ev.isdisjoint(TEST_SEEDS) and ev.isdisjoint(PILOT_SEEDS)
    assert set(TEST_SEEDS).isdisjoint(PILOT_SEEDS)


# ---------------------------------------------------------------- exploration
def test_epsilon_lineaire():
    c = DQNConfig(eps_start=1.0, eps_end=0.05, eps_decay_steps=100)
    assert linear_epsilon(0, c) == 1.0
    assert abs(linear_epsilon(50, c) - 0.525) < 1e-12
    assert linear_epsilon(100, c) == pytest.approx(0.05)
    assert linear_epsilon(10_000, c) == pytest.approx(0.05)


def test_evaluation_gloutonne_deterministe():
    """t8 : avec epsilon = 0, l'action est l'argmax et ne dépend d'aucun tirage."""
    agent = DQNAgent(10, 16, DQNConfig(), seed=0)
    x = np.random.default_rng(0).random(10).astype(np.float32)
    acts = {agent.act(x, 0.0) for _ in range(50)}
    assert acts == {int(agent.q_values(x[None])[0].argmax())}


# ---------------------------------------------------------------- mémoire de rejeu
def test_replay_circulaire():
    buf = UniformReplay(capacity=3, obs_dim=2, seed=0)
    for k in range(5):
        buf.add(np.full(2, k), k, float(k), np.full(2, k + 1), False)
    assert len(buf) == 3
    assert sorted(buf.actions.tolist()) == [2, 3, 4]      # les 2 plus anciennes écrasées


def test_replay_poids_uniformes():
    buf = UniformReplay(capacity=10, obs_dim=2, seed=0)
    for k in range(10):
        buf.add(np.zeros(2), 0, 0.0, np.zeros(2), False)
    b = buf.sample(8)
    assert b["weights"].shape == (8,) and (b["weights"] == 1).all()


# ---------------------------------------------------------------- cible et perte
def test_cible_fin_reelle_vs_troncature():
    """t6 : y = r en fin réelle ; y = r + alpha max Q_cible(x') en troncature (d = 0)."""
    r = torch.tensor([1.0, 1.0])
    d = torch.tensor([1.0, 0.0])                         # [fin réelle, troncature]
    qn = torch.tensor([[2.0, 5.0], [2.0, 5.0]])
    y = td_target(r, d, qn, alpha=0.5)
    assert y.tolist() == [1.0, 1.0 + 0.5 * 5.0]


def test_perte_huber_ponderee():
    q = torch.tensor([0.0, 0.0, 0.0])
    y = torch.tensor([0.5, 3.0, -2.0])
    w = torch.tensor([1.0, 0.5, 2.0])
    huber = torch.tensor([0.5 * 0.5 ** 2, 3.0 - 0.5, 2.0 - 0.5])
    assert weighted_huber(q, y, w).item() == pytest.approx((w * huber).mean().item())


def test_reseau_cible_copie_puis_fige():
    agent = DQNAgent(10, 16, DQNConfig(batch_size=8), seed=0)
    for p_on, p_tg in zip(agent.online.parameters(), agent.target.parameters()):
        assert torch.equal(p_on, p_tg)
    rng = np.random.default_rng(0)
    for _ in range(32):
        agent.replay.add(rng.random(10), int(rng.integers(16)), -1.0, rng.random(10), False)
    before = [p.clone() for p in agent.target.parameters()]
    agent.update()
    assert all(torch.equal(b, p) for b, p in zip(before, agent.target.parameters()))
    assert any(not torch.equal(b, p) for b, p in zip(before, agent.online.parameters()))


# ---------------------------------------------------------------- Dueling (Wang et al. 2016)
def test_dueling_decomposition():
    """Q = V + A - moyenne(A) : la moyenne de Q sur les actions vaut V."""
    from agent.networks import DuelingQNetwork
    torch.manual_seed(0)
    net = DuelingQNetwork(10, 16, (32, 32))
    x = torch.rand(5, 10)
    q = net(x)
    h = net.torso(x)
    v, adv = net.value(h), net.advantage(h)
    torch.testing.assert_close(q.mean(dim=1, keepdim=True), v)
    torch.testing.assert_close(q - q.mean(dim=1, keepdim=True), adv - adv.mean(dim=1, keepdim=True))


def test_dueling_meme_capacite():
    """Le dueling ne doit pas tester un réseau plus gros : +129 paramètres seulement (tête V)."""
    from agent.networks import build_q_network
    count = lambda n: sum(p.numel() for p in n.parameters())
    base = build_q_network(10, 16, (128, 128), dueling=False)
    duel = build_q_network(10, 16, (128, 128), dueling=True)
    assert count(duel) - count(base) == 128 + 1


# ---------------------------------------------------------------- Double DQN (van Hasselt et al. 2016)
def test_cible_double_calcul_a_la_main():
    """t5 : a* = argmax du réseau EN LIGNE, valeur lue dans le réseau CIBLE."""
    r, d = torch.tensor([0.0]), torch.tensor([0.0])
    q_online = torch.tensor([[1.0, 9.0, 3.0]])     # le réseau en ligne choisit a* = 1
    q_target = torch.tensor([[7.0, 2.0, 5.0]])     # le réseau cible vaut 2 pour a* = 1
    assert td_target(r, d, q_target, 0.5, q_online).item() == 0.5 * 2.0   # Double : 1.0
    assert td_target(r, d, q_target, 0.5).item() == 0.5 * 7.0             # DQN : max cible = 3.5


def test_agent_double_utilise_les_deux_reseaux():
    """L'agent avec double=True doit lire l'argmax dans le réseau en ligne, pas dans le cible."""
    agent = DQNAgent(10, 16, DQNConfig(double=True), seed=0)
    for p in agent.target.parameters():               # rend le réseau cible différent
        torch.nn.init.normal_(p)
    rng = np.random.default_rng(1)
    batch = {"next_obs": rng.random((6, 10)).astype(np.float32),
             "rewards": np.zeros(6, np.float32), "dones": np.zeros(6, np.float32)}
    y = agent.compute_target(batch)
    x = torch.as_tensor(batch["next_obs"])
    with torch.no_grad():
        a_star = agent.online(x).argmax(1, keepdim=True)
        expected = agent.cfg.alpha * agent.target(x).gather(1, a_star).squeeze(1)
    torch.testing.assert_close(y, expected)
    agent.cfg = agent.cfg.with_(double=False)          # sans double : max du réseau cible
    with torch.no_grad():
        torch.testing.assert_close(agent.compute_target(batch),
                                   agent.cfg.alpha * agent.target(x).max(1).values)


# ---------------------------------------------------------------- Replay priorisé (Schaul et al. 2016)
from agent.replay import SumTree, PrioritizedReplay, beta_schedule   # noqa: E402


def test_sumtree_sommes_et_recherche():
    t = SumTree(5)                                   # 8 feuilles (puissance de 2)
    t.set([0, 1, 2, 3, 4], [1.0, 2.0, 3.0, 4.0, 0.0])
    assert t.total == 10.0
    # [0,1) -> 0 ; [1,3) -> 1 ; [3,6) -> 2 ; [6,10) -> 3 ; la feuille 4 (priorité 0) jamais
    assert t.find([0.0, 0.99, 1.0, 2.99, 3.0, 5.99, 6.0, 9.99]).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    t.set([1], [6.0])
    assert t.total == 14.0 and t.get([1]).tolist() == [6.0]


def _per_buffer(priorities, omega=1.0):
    buf = PrioritizedReplay(len(priorities), 2, omega=omega, eps=0.0, seed=0)
    for k in range(len(priorities)):
        buf.add(np.zeros(2), k, 0.0, np.zeros(2), False)
    buf.update_priorities(np.arange(len(priorities)), np.array(priorities, float))
    return buf


def test_per_frequences_proportionnelles_aux_priorites():
    """t7 : P(i) = p_i / somme p ; test du χ² sur 40 000 tirages."""
    from scipy.stats import chisquare
    pr = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    buf = _per_buffer(pr)
    counts = np.zeros(5)
    for _ in range(500):
        np.add.at(counts, buf.sample(80, beta=1.0)["idx"], 1)
    assert chisquare(counts, counts.sum() * pr / pr.sum()).pvalue > 1e-3


def test_per_poids_importance():
    """t7 : w_i = (N P(i))^-beta / max w : poids <= 1, max = 1, plus faibles pour les priorités fortes."""
    pr = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    buf = _per_buffer(pr)
    b = buf.sample(64, beta=1.0)
    w, P = b["weights"], pr[b["idx"]] / pr.sum()
    assert (w <= 1.0 + 1e-6).all() and abs(w.max() - 1.0) < 1e-6
    expected = (5 * P) ** -1.0
    np.testing.assert_allclose(w, expected / expected.max(), rtol=1e-5)
    assert (buf.sample(64, beta=0.0)["weights"] == 1.0).all()        # beta = 0 : pas de correction


def test_per_exposant_omega():
    """p_i = (|delta| + eps)^omega ; omega = 0 -> toutes les priorités égales (uniforme)."""
    buf = _per_buffer([1.0, 4.0], omega=0.5)
    np.testing.assert_allclose(buf.tree.get([0, 1]), [1.0, 2.0])
    buf0 = _per_buffer([1.0, 4.0], omega=0.0)
    np.testing.assert_allclose(buf0.tree.get([0, 1]), [1.0, 1.0])


def test_per_nouvelle_transition_priorite_max():
    """Une transition neuve reçoit la plus grande priorité vue : elle sera rejouée au moins une fois."""
    buf = PrioritizedReplay(3, 2, omega=1.0, eps=0.0, seed=0)
    for k in range(2):
        buf.add(np.zeros(2), k, 0.0, np.zeros(2), False)
    buf.update_priorities(np.array([0, 1]), np.array([1.0, 9.0]))
    i = buf.add(np.zeros(2), 2, 0.0, np.zeros(2), False)
    assert buf.tree.get([i]).tolist() == [9.0]


def test_beta_recuit_jusqu_a_1():
    c = DQNConfig(beta0=0.4, total_steps=1000)
    assert beta_schedule(0, c) == pytest.approx(0.4)
    assert beta_schedule(500, c) == pytest.approx(0.7)
    assert beta_schedule(1000, c) == pytest.approx(1.0)


def test_agent_per_branche_et_met_a_jour_les_priorites():
    """Avec per=True : mémoire priorisée, et chaque mise à jour réécrit les priorités du lot."""
    agent = DQNAgent(10, 16, DQNConfig(per=True, batch_size=16), seed=0)
    assert isinstance(agent.replay, PrioritizedReplay)
    assert not isinstance(DQNAgent(10, 16, DQNConfig(), seed=0).replay, PrioritizedReplay)
    rng = np.random.default_rng(0)
    for _ in range(64):
        agent.replay.add(rng.random(10), int(rng.integers(16)), float(rng.normal()), rng.random(10), False)
    assert np.allclose(agent.replay.tree.get(np.arange(64)), 1.0)       # toutes à la priorité max
    agent.update(beta=0.5)
    assert not np.allclose(agent.replay.tree.get(np.arange(64)), 1.0)   # priorités = |delta|^omega


# ---------------------------------------------------------------- convergence vers Q* (lien avec le cours)
def test_dqn_converge_vers_q_etoile_du_cours():
    """Sur le PDM du TD2 (Ex. 2, alpha = 1/2), DQN doit retrouver Q* = r + alpha P V*.

    V* = (11/2, 8) (itération sur les valeurs du cours) donc
    Q*(1, a1) = 4.375, Q*(1, a2) = 5.5, Q*(2, a1) = 4.75, Q*(2, a2) = 8.
    Observation = état en codage one-hot ; comportement uniforme (epsilon = 1).
    """
    P = [np.array([[0.5, 0.5], [1.0, 0.0]]), np.array([[0.4, 0.6], [0.0, 1.0]])]   # P[a][i, j]
    R = np.array([[1.0, 2.0], [2.0, 4.0]])                                          # r_ia
    q_star = np.array([[4.375, 5.5], [4.75, 8.0]])
    cfg = DQNConfig(hidden=(32,), eta=1e-2, alpha=0.5, batch_size=64, buffer_size=5_000,
                    target_update=100, double=True)
    agent = DQNAgent(2, 2, cfg, seed=0, replay_seed=1)
    rng, eye, i = np.random.default_rng(0), np.eye(2, dtype=np.float32), 0
    for t in range(4_000):
        a = int(rng.integers(2))
        j = int(rng.choice(2, p=P[a][i]))
        agent.replay.add(eye[i], a, R[i, a], eye[j], False)
        i = j
        if t >= 200:
            agent.update()
        if t % cfg.target_update == 0:
            agent.sync_target()
    np.testing.assert_allclose(agent.q_values(eye), q_star, atol=0.25)
    assert agent.policy_table(eye).tolist() == [1, 1]          # stratégie optimale (a2, a2)
