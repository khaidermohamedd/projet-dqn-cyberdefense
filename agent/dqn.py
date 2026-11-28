"""Agent DQN (Mnih et al. 2015) : réseau Q, mémoire de rejeu, réseau cible, epsilon-greedy.

Mise à jour sur un lot de transitions (x, a, r, x', d) :
    cible   y = r + alpha * (1 - d) * max_a' Q_cible(x', a')
    perte   L = moyenne( Huber( Q_en_ligne(x, a) - y ) )
d = 1 seulement en fin réelle (état terminal) ; en troncature d = 0 et on amorce.
Le réseau cible est une copie figée du réseau en ligne, recopiée tous les
`target_update` pas : il stabilise la cible.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .networks import build_q_network
from .replay import make_replay


def linear_epsilon(step: int, cfg) -> float:
    """epsilon décroît linéairement de eps_start à eps_end sur eps_decay_steps pas."""
    frac = min(1.0, step / cfg.eps_decay_steps)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def td_target(rewards, dones, q_next_target, alpha, q_next_online=None):
    """Cible TD (tenseurs [B], [B], [B, |A|]).

    DQN         : y = r + alpha (1 - d) max_a' Q_cible(x', a')
    Double DQN  : a* = argmax_a' Q_en_ligne(x', a')       (le réseau EN LIGNE choisit)
                  y = r + alpha (1 - d) Q_cible(x', a*)    (le réseau CIBLE évalue)
    (van Hasselt, Guez & Silver 2016). Découpler le choix et l'évaluation réduit le
    biais de surestimation dû au max sur des estimations bruitées.
    """
    if q_next_online is None:
        q_next = q_next_target.max(dim=1).values
    else:
        a_star = q_next_online.argmax(dim=1, keepdim=True)
        q_next = q_next_target.gather(1, a_star).squeeze(1)
    return rewards + alpha * (1.0 - dones) * q_next


def weighted_huber(q_sa, y, weights):
    """Perte de Huber pondérée : moyenne de w_i * huber(q_i - y_i)."""
    return (weights * F.smooth_l1_loss(q_sa, y, reduction="none")).mean()


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg, seed: int = 0, replay_seed: int = 0):
        self.cfg = cfg
        self.n_actions = n_actions
        torch.manual_seed(seed)
        self.online = build_q_network(obs_dim, n_actions, cfg.hidden, cfg.dueling)
        self.target = build_q_network(obs_dim, n_actions, cfg.hidden, cfg.dueling)
        self.sync_target()
        self.optim = torch.optim.Adam(self.online.parameters(), lr=cfg.eta)
        self.replay = make_replay(cfg, obs_dim, seed=replay_seed)   # uniforme ou priorisé
        self.rng = np.random.default_rng(seed)      # tirages epsilon-greedy
        self.updates = 0

    # ------------------------------------------------------------ action
    @torch.no_grad()
    def q_values(self, obs_batch) -> np.ndarray:
        x = torch.as_tensor(np.asarray(obs_batch), dtype=torch.float32)
        return self.online(x).numpy()

    def act(self, obs, epsilon: float = 0.0) -> int:
        """epsilon-greedy ; epsilon = 0 -> politique gloutonne (évaluation)."""
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(self.q_values(obs[None])[0].argmax())

    def policy_table(self, obs_vectors) -> np.ndarray:
        """Action gloutonne pour chaque observation (évaluation exacte, contrat §7)."""
        return self.q_values(obs_vectors).argmax(axis=1)

    # ------------------------------------------------------------ apprentissage
    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def compute_target(self, batch) -> torch.Tensor:
        r = torch.as_tensor(batch["rewards"])
        d = torch.as_tensor(batch["dones"])
        with torch.no_grad():
            x_next = torch.as_tensor(batch["next_obs"])
            q_next_target = self.target(x_next)
            q_next_online = self.online(x_next) if self.cfg.double else None
            return td_target(r, d, q_next_target, self.cfg.alpha, q_next_online)

    def update(self, beta: float = 1.0) -> dict:
        """Une descente de gradient sur un lot tiré de la mémoire de rejeu."""
        batch = self.replay.sample(self.cfg.batch_size, beta)
        y = self.compute_target(batch)
        q = self.online(torch.as_tensor(batch["obs"]))
        q_sa = q.gather(1, torch.as_tensor(batch["actions"])[:, None]).squeeze(1)
        w = torch.as_tensor(batch["weights"])
        loss = weighted_huber(q_sa, y, w)
        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.optim.step()
        td = (y - q_sa).detach().numpy()
        self.replay.update_priorities(batch["idx"], td)
        self.updates += 1
        return {"loss": float(loss.item()), "td_abs_mean": float(np.abs(td).mean())}
