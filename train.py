"""Un entraînement = une configuration (options double/dueling/per) × un FPR × une graine.

    python train.py --double --per --fpr 0.15 --seed 3 --out results/raw/essai
    python train.py --steps 20000 --eval-every 5000        # essai rapide

Sorties (résultats BRUTS, voir agent/logger.py) dans --out :
    <run>_eval.csv      S exact, J exact, surestimation exacte... tous les eval_every pas
    <run>_episodes.csv  retour de chaque épisode d'entraînement
    <run>_config.json   configuration complète + commit git
    <run>_DONE          résumé final (présent seulement si le run est allé au bout)

Protocole (voir plan §5) :
  - évaluation EXACTE de la politique gloutonne (epsilon = 0) avec V^alpha(f) du cours ;
  - à la fin, épisodes Monte-Carlo gloutons sur un environnement d'évaluation SÉPARÉ,
    avec des graines fixes (10 000 + k) distinctes de celles de l'entraînement ;
  - en troncature (horizon T) la transition est stockée avec d = 0 : on amorce la cible.
"""
import os

# Un thread BLAS par processus, AVANT d'importer numpy (évaluation exacte ~70x plus rapide,
# et pas de sur-souscription quand plusieurs entraînements tournent en parallèle).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse          # noqa: E402
import json              # noqa: E402
import time              # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np       # noqa: E402
import torch          # noqa: E402

from agent.config import DQNConfig
from agent.dqn import DQNAgent, linear_epsilon
from agent.logger import RunLogger
from agent.replay import beta_schedule
from agent.seeding import split_seed, seed_everything, eval_seeds
from env import CyberDefenseEnv
from env.model import OBS_DIM
from env.params import N_ACTIONS, N_HOSTS
from exact import evaluate_exact


def done_flag(terminated: bool, truncated: bool) -> float:
    """d de la cible TD : 1 seulement en fin RÉELLE. La troncature n'est pas une fin."""
    return float(terminated)


def exact_eval(agent, model, alpha) -> dict:
    """Évaluation exacte de la politique gloutonne : f = O · Pi, V^alpha(f) = (I - alpha P(f))^-1 R(f)."""
    q = agent.q_values(model.obs_vectors)                # (243, 16)
    return evaluate_exact(q.argmax(axis=1), q, model, alpha)


def monte_carlo_eval(agent, cfg) -> dict:
    """Épisodes gloutons (epsilon = 0) sur un environnement d'évaluation SÉPARÉ."""
    env = CyberDefenseEnv(fpr=cfg.fpr, tpr=cfg.tpr)
    disc_returns, returns, db_hit, isolated = [], [], [], []
    for s in eval_seeds(cfg.mc_episodes):
        obs, _ = env.reset(seed=s)
        g, g_disc, disc, done, iso = 0.0, 0.0, 1.0, False, []
        while not done:
            obs, r, term, trunc, _ = env.step(agent.act(obs, 0.0))
            g, g_disc, disc = g + r, g_disc + disc * r, disc * cfg.alpha
            iso.append(float(obs[N_HOSTS:].sum()))
            done = term or trunc
        returns.append(g)
        disc_returns.append(g_disc)
        db_hit.append(float(term))
        isolated.append(np.mean(iso))
    return {"mc_return": float(np.mean(disc_returns)),          # retour ACTUALISÉ (comparable à J)
            "mc_return_undiscounted": float(np.mean(returns)),
            "db_compromised_rate": float(np.mean(db_hit)),
            "mean_isolated": float(np.mean(isolated))}


def train(cfg: DQNConfig, out_dir, verbose: bool = False) -> dict:
    torch.set_num_threads(1)                             # reproductible et parallélisable
    seeds = split_seed(cfg.seed)
    seed_everything(seeds["agent"])

    env = CyberDefenseEnv(fpr=cfg.fpr, tpr=cfg.tpr)
    if abs(env.params.alpha - cfg.alpha) > 1e-12:
        raise ValueError("alpha de l'agent différent de celui du PDM : évaluation incohérente")
    model = env.model
    agent = DQNAgent(OBS_DIM, N_ACTIONS, cfg, seed=seeds["agent"], replay_seed=seeds["replay"])
    log = RunLogger(cfg, out_dir)
    t0 = time.perf_counter()

    def evaluate_and_log(step, losses, eps, final=False):
        res = exact_eval(agent, model, cfg.alpha)
        row = {"step": step, "S_exact": res["S"], "J_exact": res["J"],
               "overest": res["overestimation"], "epsilon": eps,
               "loss": float(np.mean(losses)) if losses else float("nan"),
               "wall_time": round(time.perf_counter() - t0, 2)}
        if final:
            mc = monte_carlo_eval(agent, cfg)
            row.update({k: mc[k] for k in ("mc_return", "db_compromised_rate", "mean_isolated")})
            res = {**res, **mc}
        log.log_eval(**row)
        if verbose:
            print(f"  pas {step:7d}  S = {res['S']:.3f}  surest. = {res['overestimation']:+.2f}  eps = {eps:.2f}")
        return res

    evaluate_and_log(0, [], cfg.eps_start)               # point de départ de la courbe
    obs, _ = env.reset(seed=seeds["env"])
    ep_ret, ep_len, episode, losses = 0.0, 0, 0, []
    for t in range(1, cfg.total_steps + 1):
        eps = linear_epsilon(t, cfg)
        a = agent.act(obs, eps)
        nxt, r, term, trunc, _ = env.step(a)
        agent.replay.add(obs, a, r, nxt, done_flag(term, trunc))
        ep_ret, ep_len = ep_ret + r, ep_len + 1
        if term or trunc:
            episode += 1
            log.log_episode(episode=episode, step=t, **{"return": round(ep_ret, 4)},
                            length=ep_len, terminated=int(term))
            obs, _ = env.reset()
            ep_ret, ep_len = 0.0, 0
        else:
            obs = nxt

        if t >= cfg.learning_starts and t % cfg.train_freq == 0:
            losses.append(agent.update(beta_schedule(t, cfg))["loss"])
        if t % cfg.target_update == 0:
            agent.sync_target()
        if t % cfg.eval_every == 0 or t == cfg.total_steps:
            last = evaluate_and_log(t, losses, eps, final=(t == cfg.total_steps))
            losses = []

    log.close()
    summary = {"run_id": log.id, "config": cfg.to_dict(), "final_S": last["S"],
               "final_J": last["J"], "final_overest": last["overestimation"],
               "mc_return": last["mc_return"], "mc_return_undiscounted": last["mc_return_undiscounted"],
               "db_compromised_rate": last["db_compromised_rate"], "mean_isolated": last["mean_isolated"],
               "episodes": episode, "wall_time": round(time.perf_counter() - t0, 1)}
    log.done_marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("double", "dueling", "per"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--fpr", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--out", default="results/raw/manual")
    ap.add_argument("--steps", type=int, help="remplace total_steps (essais rapides uniquement)")
    ap.add_argument("--eval-every", type=int, help="remplace eval_every (essais rapides uniquement)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = DQNConfig.load(a.config).with_(double=a.double, dueling=a.dueling, per=a.per,
                                         fpr=a.fpr, seed=a.seed)
    if a.steps:
        cfg = cfg.with_(total_steps=a.steps)
    if a.eval_every:
        cfg = cfg.with_(eval_every=a.eval_every)
    print(f"Entraînement {cfg.name}  FPR = {cfg.fpr}  graine = {cfg.seed}  ({cfg.total_steps} pas)")
    s = train(cfg, a.out, verbose=True)
    print(f"Fin : S = {s['final_S']:.3f}  retour MC actualisé = {s['mc_return']:.2f}  "
          f"({s['wall_time']} s)")


if __name__ == "__main__":
    main()
