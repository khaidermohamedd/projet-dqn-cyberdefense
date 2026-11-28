"""Contrôle de bon fonctionnement (Jour 2) : le DQN de base apprend-il CartPole ?

Ce n'est PAS une expérience du projet : seulement une vérification que la boucle
d'apprentissage (rejeu, réseau cible, epsilon-greedy, cible TD) est correcte, sur un
problème connu. Critère : retour moyen glouton >= 195 sur 20 épisodes.

    python scripts/sanity_cartpole.py [--steps 50000] [--seed 0] [--double] [--dueling] [--per]
"""
import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.config import DQNConfig           # noqa: E402
from agent.dqn import DQNAgent, linear_epsilon  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    # Réglages par défaut : ceux qui apprennent en 50k pas (journal du 28/11 : 162 au lieu de
    # ~22 pour l'aléatoire). Les réglages CleanRL (eta 2.5e-4, train_freq 10, 200k pas)
    # n'apprenaient pas avec seulement ~19k mises à jour (9.4) : voir docs/sanity_checks.md.
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eta", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--buffer", type=int, default=50_000)
    ap.add_argument("--learning-starts", type=int, default=1_000)
    ap.add_argument("--train-freq", type=int, default=1)
    ap.add_argument("--target-update", type=int, default=500)
    ap.add_argument("--eps-frac", type=float, default=0.2, help="part du budget pour la décroissance d'epsilon")
    for f in ("double", "dueling", "per"):
        ap.add_argument(f"--{f}", action="store_true")
    args = ap.parse_args()

    cfg = DQNConfig(double=args.double, dueling=args.dueling, per=args.per,
                    hidden=(128, 128), eta=args.eta, alpha=0.99, batch_size=args.batch,
                    buffer_size=args.buffer, learning_starts=args.learning_starts,
                    train_freq=args.train_freq, target_update=args.target_update,
                    eps_decay_steps=int(args.eps_frac * args.steps),
                    total_steps=args.steps, seed=args.seed)
    t0 = time.perf_counter()
    env = gym.make("CartPole-v1")
    agent = DQNAgent(4, 2, cfg, seed=args.seed, replay_seed=args.seed + 1)
    obs, _ = env.reset(seed=args.seed)
    ep_ret, returns = 0.0, []
    for t in range(1, cfg.total_steps + 1):
        a = agent.act(obs, linear_epsilon(t, cfg))
        nxt, r, term, trunc, _ = env.step(a)
        agent.replay.add(obs, a, r, nxt, term)      # fin réelle seulement : term
        obs, ep_ret = nxt, ep_ret + r
        if term or trunc:
            returns.append(ep_ret)
            obs, ep_ret = env.reset(), 0.0
            obs = obs[0]
        if t > cfg.learning_starts and t % cfg.train_freq == 0:
            agent.update(beta=min(1.0, cfg.beta0 + (1 - cfg.beta0) * t / cfg.total_steps))
        if t % cfg.target_update == 0:
            agent.sync_target()
        if t % 20_000 == 0:
            print(f"pas {t:6d}  retour moyen (20 derniers épisodes) = {np.mean(returns[-20:]):6.1f}")

    # Évaluation gloutonne (epsilon = 0) sur un environnement séparé
    ev = gym.make("CartPole-v1")
    scores = []
    for k in range(20):
        o, _ = ev.reset(seed=10_000 + k)
        done, g = False, 0.0
        while not done:
            o, r, te, tr, _ = ev.step(agent.act(o, 0.0))
            g, done = g + r, te or tr
        scores.append(g)
    print(f"Évaluation gloutonne : {np.mean(scores):.1f} ± {np.std(scores):.1f}  "
          f"-> {'OK' if np.mean(scores) >= 195 else 'ÉCHEC'}   ({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
