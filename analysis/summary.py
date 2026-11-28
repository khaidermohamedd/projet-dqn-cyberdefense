"""Résumé rapide des résultats bruts d'une campagne (lecture des CSV, aucune donnée recopiée).

    python -m analysis.summary results/raw/smoke
    python -m analysis.summary results/raw/pilot --by-dir     # un groupe par réglage du pilote

Pour chaque groupe : nombre de runs, S final moyen (moyenne des 5 dernières évaluations,
± écart-type entre graines), aire sous la courbe de S
(moyenne de S sur les points d'évaluation, sans le point de départ), surestimation finale
(moyenne des 5 dernières évaluations),
retour Monte-Carlo actualisé, part d'épisodes avec la base compromise.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_eval(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


LAST_K = 5      # S final et surestimation finale = moyenne des 5 dernières évaluations (130k-150k pas), cf. PROTOCOL.md §6


def run_metrics(rows) -> dict:
    steps = np.array([int(r["step"]) for r in rows])
    S = np.array([float(r["S_exact"]) for r in rows])
    over = np.array([float(r["overest"]) for r in rows])
    last = rows[-1]
    num = lambda k: float(last[k]) if last.get(k, "") != "" else np.nan
    return {"final_S": S[-LAST_K:].mean(), "last_S": S[-1], "auc_S": S[steps > 0].mean(),
            "overest": over[-LAST_K:].mean(),
            "mc_return": num("mc_return"), "db_rate": num("db_compromised_rate"),
            "isolated": num("mean_isolated"), "steps": int(steps[-1])}


def collect(root: Path, by_dir: bool):
    groups = defaultdict(list)
    for p in sorted(root.rglob("*_eval.csv")):
        if not p.with_name(p.name.replace("_eval.csv", "_DONE")).exists():
            continue                                   # run incomplet : ignoré
        rows = load_eval(p)
        key = str(p.parent.relative_to(root)) if by_dir else f"{rows[0]['config']} | fpr {rows[0]['fpr']}"
        groups[key].append(run_metrics(rows))
    return groups


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--by-dir", action="store_true", help="regrouper par sous-dossier (pilote)")
    a = ap.parse_args(argv)
    groups = collect(a.root, a.by_dir)
    if not groups:
        print("aucun run terminé dans", a.root)
        return
    print(f"{'groupe':38s} {'n':>3s} {'S final':>15s} {'AUC S':>7s} {'surest.':>8s} {'MC ret.':>8s} {'base comp.':>10s}")
    for key in sorted(groups, key=lambda k: -np.mean([m["final_S"] for m in groups[k]])):
        ms = groups[key]
        S = np.array([m["final_S"] for m in ms])
        mean = lambda k: np.nanmean([m[k] for m in ms])
        print(f"{key:38s} {len(ms):3d} {S.mean():7.3f} ± {S.std(ddof=1) if len(S) > 1 else 0:5.3f} "
              f"{mean('auc_S'):7.3f} {mean('overest'):8.2f} {mean('mc_return'):8.2f} {mean('db_rate'):10.2f}")


if __name__ == "__main__":
    main()
