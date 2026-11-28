"""Lance une campagne d'entraînements en parallèle (un processus par cœur).

    python run_campaign.py smoke              # 8 configs x 1 graine, 30k pas (vérification)
    python run_campaign.py pilot              # DQN de base, graines 900-902, réglages candidats
    python run_campaign.py main               # 8 configs x 10 graines, FPR 0.15
    python run_campaign.py variation          # 8 configs x 10 graines, FPR 0.05 et 0.30
    python run_campaign.py main --workers 6 --dry-run

Reprise automatique : un entraînement déjà terminé (fichier <run>_DONE présent) est sauté,
donc on peut relancer la même commande après une interruption.
Résultats bruts : results/raw/<campagne>/...
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                    # noqa: E402
import itertools                                   # noqa: E402
import json                                        # noqa: E402
import time                                        # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed   # noqa: E402
from pathlib import Path                           # noqa: E402

from agent.config import DQNConfig, FLAGS          # noqa: E402
from agent.logger import run_id                    # noqa: E402
from agent.seeding import TEST_SEEDS, PILOT_SEEDS  # noqa: E402

RESULTS = Path("results/raw")
ALL_FLAGS = [dict(zip(FLAGS, bits)) for bits in itertools.product([False, True], repeat=3)]


def factorial_grid(base: DQNConfig, fprs, seeds):
    """Plan factoriel 2³ complet : chaque combinaison d'options x chaque FPR x chaque graine."""
    return [base.with_(**flags, fpr=fpr, seed=s) for fpr in fprs for flags in ALL_FLAGS for s in seeds]


def pilot_grid(base: DQNConfig, settings_path="configs/pilot.json"):
    """Pilote d'hyperparamètres : DQN de base UNIQUEMENT, graines pilotes, réglages candidats."""
    settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))["settings"]
    jobs = []
    for st in settings:
        overrides = {k: (tuple(v) if k == "hidden" else v) for k, v in st["overrides"].items()}
        for s in PILOT_SEEDS:
            jobs.append((st["id"], base.with_(**overrides, seed=s)))
    return jobs


def build_jobs(campaign: str, base: DQNConfig):
    """Liste de (sous-dossier, config) pour une campagne."""
    if campaign == "main":
        return [("main", c) for c in factorial_grid(base, [0.15], TEST_SEEDS)]
    if campaign == "variation":
        return [("variation", c) for c in factorial_grid(base, [0.05, 0.30], TEST_SEEDS)]
    if campaign == "smoke":
        short = base.with_(total_steps=30_000, eval_every=5_000, eps_decay_steps=10_000, mc_episodes=20)
        return [("smoke", c) for c in factorial_grid(short, [0.15], [0])]
    if campaign == "pilot":
        return [(f"pilot/{sid}", c) for sid, c in pilot_grid(base)]
    raise ValueError(f"campagne inconnue : {campaign}")


def _run_one(sub: str, cfg_dict: dict) -> dict:
    """Exécuté dans un processus fils : un entraînement complet."""
    from train import train                    # import ici : chaque processus a son PyTorch
    cfg = DQNConfig.from_dict(cfg_dict)
    return train(cfg, RESULTS / sub)


def is_done(sub: str, cfg: DQNConfig) -> bool:
    return (RESULTS / sub / f"{run_id(cfg)}_DONE").exists()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign", choices=["smoke", "pilot", "main", "variation"])
    ap.add_argument("--config", default="configs/base.json")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--dry-run", action="store_true", help="affiche les entraînements sans les lancer")
    a = ap.parse_args(argv)

    base = DQNConfig.load(a.config)
    jobs = build_jobs(a.campaign, base)
    todo = [(sub, c) for sub, c in jobs if not is_done(sub, c)]
    print(f"Campagne {a.campaign} : {len(jobs)} entraînements, {len(jobs) - len(todo)} déjà faits, "
          f"{len(todo)} à lancer sur {a.workers} processus.")
    if a.dry_run:
        for sub, c in todo:
            print(f"  {sub}/{run_id(c)}")
        return

    t0, done = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(_run_one, sub, c.to_dict()): (sub, c) for sub, c in todo}
        for fut in as_completed(futures):
            sub, c = futures[fut]
            done += 1
            try:
                s = fut.result()
                print(f"[{done}/{len(todo)}] {sub}/{s['run_id']}  S = {s['final_S']:.3f}  "
                      f"({s['wall_time']:.0f} s, total {time.perf_counter() - t0:.0f} s)", flush=True)
            except Exception as e:                       # un échec n'arrête pas la campagne
                print(f"[{done}/{len(todo)}] ÉCHEC {sub}/{run_id(c)} : {e!r}", flush=True)


if __name__ == "__main__":
    main()
