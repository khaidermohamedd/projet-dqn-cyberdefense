"""Analyses exploratoires (hors protocole) : les baisses de S observées et leur explication.

    python -m analysis.exploratoire results/raw/main results/raw/variation --out results/analysis/exploratoire.csv

Rien ici n'est un test pré-enregistré : pas de correction de Holm, les p-valeurs sont indicatives.
Les décisions sur H1 à H4 restent celles de analysis/stats.py.

Pour chaque FPR (toutes configurations et graines confondues) :
  pic_moins_final  meilleur S d'un run au cours de l'entraînement - son S final (moyenne des 5 dernières évaluations)
  tendance_fin     S moyen sur 130k-150k - S moyen sur 100k-125k, par run : une vraie dégradation
                   en fin d'entraînement donnerait une valeur négative
  ecart_type_fin   écart-type de S d'un run entre 100k et 150k (oscillation de la politique gloutonne)
  max_moins_moy    max - moyenne de S d'un run entre 100k et 150k : ce que l'on « perd » en lisant le pic
                   d'une courbe qui oscille au lieu de son niveau
  creux_debut      plus forte baisse de la courbe moyenne avant 60k (pic puis creux)
  sous_heuristique nombre de runs dont le S final est sous la meilleure heuristique (valeur exacte)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from analysis.stats import bootstrap_ci, load_runs, wilcoxon_p

FPRS = (0.05, 0.15, 0.30)


def _window(steps, lo, hi):
    return (steps >= lo) & (steps <= hi)


def early_dip(steps, mean_curve, until=60_000):
    """Plus forte baisse « pic puis creux » de la courbe moyenne avant `until` : (baisse, pas du pic, pas du creux)."""
    idx = np.flatnonzero((steps > 0) & (steps <= until))
    best = (0.0, None, None)
    for a in idx:
        for b in idx[idx > a]:
            if mean_curve[a] - mean_curve[b] > best[0]:
                best = (float(mean_curve[a] - mean_curve[b]), int(steps[a]), int(steps[b]))
    return best


def drops(runs, fpr, best_heuristic=None) -> dict:
    sel = [r for r in runs if abs(r["fpr"] - fpr) < 1e-9]
    steps = sel[0]["steps"]
    Y = np.vstack([r["S_curve"] for r in sel])                     # (runs, évaluations)
    final = np.array([r["final_S"] for r in sel])
    end = _window(steps, 100_000, 150_000)
    trend = Y[:, _window(steps, 130_000, 150_000)].mean(1) - Y[:, _window(steps, 100_000, 125_000)].mean(1)
    dip, dip_from, dip_to = early_dip(steps, Y.mean(0))
    out = {"fpr": fpr, "n_runs": len(sel), "S_final": float(final.mean()),
           "pic_moins_final": float((Y[:, steps > 0].max(1) - final).mean()),
           "tendance_fin": float(trend.mean()), "tendance_fin_ci95": bootstrap_ci(trend),
           "tendance_fin_p": wilcoxon_p(trend),
           "ecart_type_fin": float(Y[:, end].std(1).mean()),
           "max_moins_moy": float((Y[:, end].max(1) - Y[:, end].mean(1)).mean()),
           "creux_debut": dip, "creux_debut_de": dip_from, "creux_debut_a": dip_to}
    if best_heuristic is not None:
        out["meilleure_heuristique"] = best_heuristic
        out["sous_heuristique"] = int((final < best_heuristic).sum())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", type=Path, nargs="+", help="dossiers de résultats bruts (main, variation)")
    ap.add_argument("--out", type=Path, help="fichier CSV de sortie")
    a = ap.parse_args(argv)

    from analysis.plots import heuristic_scores
    runs = [r for root in a.roots for r in load_runs(root)]
    rows = []
    for fpr in FPRS:
        if not any(abs(r["fpr"] - fpr) < 1e-9 for r in runs):
            continue
        d = drops(runs, fpr, max(heuristic_scores(fpr).values()))
        rows.append(d)
        lo, hi = d["tendance_fin_ci95"]
        print(f"FPR {fpr:.2f} ({d['n_runs']} runs) : S final {d['S_final']:.3f}")
        print(f"  pic - final            {d['pic_moins_final']:.3f}")
        print(f"  tendance fin (130-150k moins 100-125k)  {d['tendance_fin']:+.4f}  IC95 [{lo:+.4f} ; {hi:+.4f}]  "
              f"p = {d['tendance_fin_p']:.3f}")
        print(f"  oscillation 100-150k   écart-type {d['ecart_type_fin']:.3f}, max - moyenne {d['max_moins_moy']:.3f}")
        if d["creux_debut_de"] is not None:
            print(f"  creux de début (courbe moyenne)  {d['creux_debut']:.3f}  de {d['creux_debut_de'] // 1000}k "
                  f"à {d['creux_debut_a'] // 1000}k")
        print(f"  runs sous la meilleure heuristique ({d['meilleure_heuristique']:.3f}) : "
              f"{d['sous_heuristique']}/{d['n_runs']}\n")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        flat = [{**{k: v for k, v in r.items() if k != "tendance_fin_ci95"},
                 "tendance_fin_ci95_low": r["tendance_fin_ci95"][0],
                 "tendance_fin_ci95_high": r["tendance_fin_ci95"][1]} for r in rows]
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat[0]))
            w.writeheader()
            w.writerows(flat)
        print(f"Tableau écrit dans {a.out}")


if __name__ == "__main__":
    main()
