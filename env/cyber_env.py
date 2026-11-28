"""Environnement Gymnasium de cyberdéfense (défensif et simulé uniquement).

Contrat d'interface (§7 du plan) :
    env = CyberDefenseEnv(fpr=0.15, tpr=0.90, seed=s)
    obs, info = env.reset(seed=s)          # obs : float32[10] = [alerte_1..5, isolé_1..5]
    obs, r, terminated, truncated, info = env.step(a)   # a dans Discrete(16)
    info["state_index"]                    # état caché : logs uniquement, jamais pour l'agent
    env.model                              # PDM explicite (P, R, O, mu)

terminated = True  : vraie fin (base de données compromise) -> cible = r
truncated  = True  : horizon T atteint (fin artificielle)    -> cible = r + alpha max Q(s')
"""
from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .params import EnvParams, N_HOSTS, N_ACTIONS, C, H5
from . import model as M


class CyberDefenseEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, fpr: float = 0.15, tpr: float = 0.90, seed=None,
                 params: EnvParams | None = None):
        super().__init__()
        prm = params if params is not None else EnvParams()
        self.params = replace(prm, fpr=fpr, tpr=tpr)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(M.OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self._seed = seed
        self._model = None
        self.status = None
        self.t = 0

    # Le PDM explicite est construit à la demande (≈ 1 s) puis mis en cache
    @property
    def model(self) -> M.MDPModel:
        if self._model is None:
            self._model = M.build_model(self.params)
        return self._model

    # ------------------------------------------------------------ API Gymnasium
    def reset(self, *, seed=None, options=None):
        if seed is None and self._seed is not None:
            seed, self._seed = self._seed, None
        super().reset(seed=seed)
        self.status = M.INITIAL_STATUS
        self.t = 0
        return self._observe(), self._info()

    def step(self, a):
        assert self.status is not None, "appeler reset() avant step()"
        a = int(a)
        assert self.action_space.contains(a)
        prm = self.params
        post, c_act = M.post_action(self.status, a, prm)
        reward = -(c_act + M.state_cost(post, prm))

        D = M.host_next_dists(post, prm)
        u = self.np_random.random(N_HOSTS)
        nxt = tuple(int(np.searchsorted(np.cumsum(D[k]), u[k], side="right")) for k in range(N_HOSTS))
        nxt = tuple(min(x, 3) for x in nxt)          # garde-fou d'arrondi
        self.t += 1

        terminated = nxt[H5] == C
        if terminated:
            reward -= prm.cost_db
            self.status = None                       # état terminal absorbant
            obs = np.zeros(M.OBS_DIM, dtype=np.float32)
            info = {"state_index": M.TERMINAL, "t": self.t}
        else:
            self.status = nxt
            obs, info = self._observe(), self._info()
        truncated = (not terminated) and self.t >= prm.horizon
        return obs, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------ outils
    def _observe(self):
        Q = M.obs_codes_dist(self.status, self.params)
        u = self.np_random.random(N_HOSTS)
        codes = [int(np.searchsorted(np.cumsum(Q[k]), u[k], side="right")) for k in range(N_HOSTS)]
        codes = [min(c, 2) for c in codes]
        return M.obs_vector_from_codes(codes)

    def _info(self):
        return {"state_index": M.encode_state(self.status), "t": self.t}

    def set_state(self, i: int):
        """Place l'environnement dans l'état caché i. TESTS UNIQUEMENT."""
        self.status = M.decode_state(i)
        return self._observe()

    def render(self):
        if self.status is None:
            return "TERMINAL (base de données compromise)"
        return " ".join(f"H{k + 1}:{'VPCX'[s]}" for k, s in enumerate(self.status))
