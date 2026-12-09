"""Analyse statistique pré-enregistrée (protocole fixé au tag protocol-v1), à partir des CSV bruts uniquement.

    python -m analysis.stats results/raw/main                         # H1, H3, H4 + tableau des configs
    python -m analysis.stats results/raw/main --h2 results/raw/variation   # + H2
    python -m analysis.stats results/raw/main --out results/analysis       # écrit aussi les CSV

Contenu :
  - par configuration : moyenne et IC à 95 % (bootstrap percentile sur les graines) ;
  - effets factoriels 2³ (codage -1/+1), calculés graine par graine puis résumés par
    IC bootstrap + test de Wilcoxon apparié exact + correction de Holm par famille de 7 effets ;
  - H2 : Δ_s = effet du PER à FPR 0,05 - effet du PER à FPR 0,30, test unique ;
  - règle de décision : « effet », « absence d'effet pratique » (TOST) ou « non concluant ».
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from analysis.summary import load_eval, run_metrics

FACTORS = ("double", "dueling", "per")
# Les 7 effets du plan 2³ : 3 principaux, 3 interactions d'ordre 2, 1 d'ordre 3
EFFECTS = [c for r in (1, 2, 3) for c in itertools.combinations(FACTORS, r)]
SESOI = {"final_S": 0.05, "overest": 1.76}       # protocole fixé au tag protocol-v1
N_BOOT = 10_000
BOOT_SEED = 12345                                 # graine du bootstrap (résultats reproductibles)


# ---------------------------------------------------------------- chargement
def load_runs(root) -> list:
    """Un dict par run terminé : options, fpr, graine, métriques (summary.run_metrics), courbe de S."""
    runs = []
    for p in sorted(Path(root).rglob("*_eval.csv")):
        if not p.with_name(p.name.replace("_eval.csv", "_DONE")).exists():
            continue
        rows = load_eval(p)
        r0 = rows[0]
        runs.append({"config": r0["config"], "fpr": float(r0["fpr"]), "seed": int(r0["seed"]),
                     **{f: int(r0[f]) for f in FACTORS}, **run_metrics(rows),
                     "steps": np.array([int(r["step"]) for r in rows]),
                     "S_curve": np.array([float(r["S_exact"]) for r in rows])})
    return runs


def by_config_and_seed(runs, metric, fpr=None) -> dict:
    """{(double, dueling, per): {graine: valeur}} pour une métrique (et un FPR donné)."""
    out = {}
    for r in runs:
        if fpr is not None and abs(r["fpr"] - fpr) > 1e-9:
            continue
        out.setdefault(tuple(r[f] for f in FACTORS), {})[r["seed"]] = r[metric]
    return out


# ---------------------------------------------------------------- outils statistiques
def bootstrap_ci(values, level=0.95, n_boot=N_BOOT, seed=BOOT_SEED):
    """IC percentile de la moyenne, en rééchantillonnant les graines avec remise."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    q = (1 - level) / 2
    return float(np.quantile(means, q)), float(np.quantile(means, 1 - q))


def wilcoxon_p(values) -> float:
    """Test des rangs signés de Wilcoxon, bilatéral, exact ; p = 1 si toutes les valeurs sont nulles."""
    v = np.asarray(values, dtype=float)
    if np.allclose(v, 0):
        return 1.0
    return float(wilcoxon(v, alternative="two-sided", method="exact").pvalue)


def holm(pvalues) -> np.ndarray:
    """Correction de Holm (pas à pas descendante) : p ajustées, même ordre que l'entrée."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def decide(ci95, ci90, p, sesoi, alpha=0.05) -> str:
    """Règle de décision pré-enregistrée (protocole fixé au tag protocol-v1)."""
    if (ci95[0] > 0 or ci95[1] < 0) and p < alpha:
        return "effet"
    if -sesoi <= ci90[0] and ci90[1] <= sesoi:
        return "absence d'effet pratique"
    return "non concluant"


# ---------------------------------------------------------------- effets factoriels
def sign(cfg, effect) -> int:
    """Signe de la configuration pour un effet : produit des codes -1/+1 des facteurs concernés."""
    s = 1
    for f in effect:
        s *= 1 if cfg[FACTORS.index(f)] else -1
    return s


def effect_per_seed(table: dict, effect) -> dict:
    """Effet pour chaque graine : moyenne des 4 configs de signe + moins moyenne des 4 de signe -."""
    configs = list(itertools.product([0, 1], repeat=3))
    missing = [c for c in configs if c not in table]
    if missing:
        raise ValueError(f"configurations manquantes : {missing}")
    seeds = sorted(set.intersection(*(set(table[c]) for c in configs)))
    return {s: sum(sign(c, effect) * table[c][s] for c in configs) / 4.0 for s in seeds}


def summarize(values) -> dict:
    """Moyenne sur les graines, IC bootstrap à 95 % et 90 %, p de Wilcoxon (non corrigée)."""
    v = np.asarray(list(values), dtype=float)
    return {"n": len(v), "mean": float(v.mean()), "ci95": bootstrap_ci(v, 0.95),
            "ci90": bootstrap_ci(v, 0.90), "p": wilcoxon_p(v)}


def factorial_analysis(runs, metric, fpr=0.15) -> list:
    """Les 7 effets d'une famille (une métrique), avec Holm à l'intérieur de la famille."""
    table = by_config_and_seed(runs, metric, fpr)
    rows = []
    for eff in EFFECTS:
        per_seed = effect_per_seed(table, eff)
        rows.append({"effect": " x ".join(eff), "metric": metric, **summarize(per_seed.values())})
    for row, p_adj in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = float(p_adj)
        row["decision"] = decide(row["ci95"], row["ci90"], row["p_holm"], SESOI[metric])
    return rows


def h2_analysis(runs_variation) -> dict:
    """H2 : Δ_s = effet du PER à FPR 0,05 - effet du PER à FPR 0,30 (apparié par graine), test unique."""
    lo = effect_per_seed(by_config_and_seed(runs_variation, "final_S", 0.05), ("per",))
    hi = effect_per_seed(by_config_and_seed(runs_variation, "final_S", 0.30), ("per",))
    seeds = sorted(set(lo) & set(hi))
    delta = [lo[s] - hi[s] for s in seeds]
    out = {"effect": "PER(FPR 0,05) - PER(FPR 0,30)", "metric": "final_S", **summarize(delta),
           "per_effect_fpr005": float(np.mean([lo[s] for s in seeds])),
           "per_effect_fpr030": float(np.mean([hi[s] for s in seeds]))}
    out["p_holm"] = out["p"]                                   # pas de Holm pour H2 (test unique)
    out["decision"] = decide(out["ci95"], out["ci90"], out["p"], SESOI["final_S"])
    return out


def config_table(runs, metric="final_S", fpr=0.15) -> list:
    """Moyenne et IC à 95 % de chaque configuration."""
    table = by_config_and_seed(runs, metric, fpr)
    out = []
    for cfg, vals in sorted(table.items()):
        v = np.array(list(vals.values()))
        name = "+".join(f for f, on in zip(FACTORS, cfg) if on) or "base"
        out.append({"config": name, "metric": metric, "n": len(v), "mean": float(v.mean()),
                    "ci95": bootstrap_ci(v, 0.95)})
    return sorted(out, key=lambda r: -r["mean"])


def curve_band(runs, config, fpr=0.15, level=0.95):
    """Courbe moyenne de S d'une configuration et bande d'IC (bootstrap par point d'évaluation)."""
    sel = [r for r in runs if r["config"] == config and abs(r["fpr"] - fpr) < 1e-9]
    steps = sel[0]["steps"]
    Y = np.vstack([r["S_curve"] for r in sel])                 # (graines, points)
    bands = np.array([bootstrap_ci(Y[:, k], level) for k in range(Y.shape[1])])
    return steps, Y.mean(axis=0), bands[:, 0], bands[:, 1]


# ---------------------------------------------------------------- sorties
def _fmt_ci(ci):
    return f"[{ci[0]:+.3f} ; {ci[1]:+.3f}]"


def write_csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = []
    for r in rows:
        d = dict(r)
        for k in ("ci95", "ci90"):
            if k in d:
                d[f"{k}_low"], d[f"{k}_high"] = d.pop(k)
        flat.append(d)
    fields = list(dict.fromkeys(k for d in flat for k in d))   # toutes les colonnes (la ligne H2 en a plus)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flat)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("main_root", type=Path)
    ap.add_argument("--h2", type=Path, help="dossier de la campagne de variation")
    ap.add_argument("--out", type=Path, help="dossier où écrire les tableaux CSV")
    a = ap.parse_args(argv)

    runs = load_runs(a.main_root)
    print(f"{len(runs)} runs terminés dans {a.main_root}\n")
    configs = config_table(runs)
    print("S final par configuration (moyenne, IC 95 %)")
    for r in configs:
        print(f"  {r['config']:22s} n={r['n']:2d}  {r['mean']:.3f}  {_fmt_ci(r['ci95'])}")

    families = {"final_S": "S final (H3, H4)", "overest": "surestimation finale (H1)"}
    all_rows = []
    for metric, title in families.items():
        rows = factorial_analysis(runs, metric)
        all_rows += rows
        print(f"\nEffets sur {title} — Holm sur 7 effets, SESOI = {SESOI[metric]}")
        for r in rows:
            print(f"  {r['effect']:26s} {r['mean']:+.3f}  IC95 {_fmt_ci(r['ci95'])}  "
                  f"p = {r['p']:.4f}  p_Holm = {r['p_holm']:.4f}  -> {r['decision']}")

    if a.h2:
        h = h2_analysis(load_runs(a.h2))
        all_rows.append(h)
        print(f"\nH2 : effet du PER {h['per_effect_fpr005']:+.3f} (FPR 0,05) vs {h['per_effect_fpr030']:+.3f} "
              f"(FPR 0,30) ; Δ = {h['mean']:+.3f}  IC95 {_fmt_ci(h['ci95'])}  p = {h['p']:.4f}  -> {h['decision']}")

    if a.out:
        write_csv(configs, a.out / "configs.csv")
        write_csv(all_rows, a.out / "effects.csv")
        print(f"\nTableaux écrits dans {a.out}")


if __name__ == "__main__":
    main()
