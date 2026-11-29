"""Figures du rapport, produites uniquement à partir des CSV bruts.

    python -m analysis.plots results/raw/main --out results/figures/main
    python -m analysis.plots results/raw/main --h2 results/raw/variation --out results/figures

Figures (PNG 200 dpi + PDF vectoriel pour LaTeX) :
  courbes.*     S exact au cours de l'entraînement, une petite figure par configuration
                (moyenne + bande d'IC 95 %), DQN de base en gris et meilleure heuristique en pointillés
  scores.*      S final par configuration (moyenne, IC 95 %), classé, avec les heuristiques
  effets.*      les 7 effets factoriels sur S final et sur la surestimation (IC 95 %, bande SESOI)
  h2.*          effet du PER selon le taux de fausses alertes
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from analysis.stats import (SESOI, config_table, curve_band, factorial_analysis,   # noqa: E402
                            h2_analysis, effect_per_seed, by_config_and_seed, bootstrap_ci, load_runs)

# Palette : une seule teinte pour les données (identité donnée par le titre de chaque panneau),
# gris pour les références, encres de texte neutres, grille discrète.
BLUE, BLUE_BAND = "#257de0", "#257de0"
REF, REF_SOFT = "#7a7a7a", "#bdbdbd"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ["base", "double", "dueling", "per", "double+dueling", "double+per", "dueling+per",
         "double+dueling+per"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.edgecolor": REF_SOFT, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.solid_capstyle": "round",
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def heuristic_scores(fpr: float) -> dict:
    """S exact des références (même formule que l'agent : f = O·Π, V^α(f))."""
    from baselines.heuristics import BASELINES
    from env import CyberDefenseEnv
    from exact import ExactEvaluator
    ev = ExactEvaluator(CyberDefenseEnv(fpr=fpr).model)
    return {name: ev.evaluate_obs_policy(mk())["S"] for name, mk in BASELINES.items() if name != "aleatoire"}


def fr(x: float, fmt: str = "+.3f") -> str:
    """Nombre au format français (virgule décimale)."""
    return format(x, fmt).replace(".", ",")


def _french_ticks(fig):
    """Virgule décimale sur les axes numériques (les axes à étiquettes texte ne sont pas touchés)."""
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(f)


def _save(fig, out: Path, name: str):
    _french_ticks(fig)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def plot_curves(runs, out: Path, fpr=0.15, best_heuristic=None):
    configs = [c for c in ORDER if any(r["config"] == c and abs(r["fpr"] - fpr) < 1e-9 for r in runs)]
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), sharex=True, sharey=True)
    base = curve_band(runs, "base", fpr) if "base" in configs else None
    for ax, cfg in zip(axes.ravel(), configs):
        steps, mean, lo, hi = curve_band(runs, cfg, fpr)
        k = steps / 1000
        if base is not None and cfg != "base":
            ax.plot(base[0] / 1000, base[1], color=REF_SOFT, lw=1.5, zorder=1)
        if best_heuristic is not None:
            ax.axhline(best_heuristic, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.fill_between(k, lo, hi, color=BLUE_BAND, alpha=0.12, lw=0, zorder=2)
        ax.plot(k, mean, color=BLUE, lw=2, zorder=3)
        ax.set_title(cfg, loc="left")
    for ax in axes.ravel()[len(configs):]:
        ax.set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("pas d'entraînement (milliers)")
    for ax in axes[:, 0]:
        ax.set_ylabel("S exact")
    handles = [plt.Line2D([], [], color=BLUE, lw=2, label="configuration (moyenne, IC 95 %)"),
               plt.Line2D([], [], color=REF_SOFT, lw=1.5, label="DQN de base")]
    if best_heuristic is not None:
        handles.append(plt.Line2D([], [], color=REF, lw=1, ls=(0, (4, 3)), label="meilleure heuristique"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, out, "courbes")


def plot_scores(runs, out: Path, fpr=0.15, heuristics=None):
    """Classement unique : les 8 configurations (moyenne, IC 95 %) et les heuristiques (valeur exacte)."""
    rows = [{**r, "kind": "dqn"} for r in config_table(runs, "final_S", fpr)]
    rows += [{"config": "heuristique : " + n.replace("_", " "), "mean": s, "kind": "ref"}
             for n, s in (heuristics or {}).items()]
    rows = sorted(rows, key=lambda r: r["mean"])                     # meilleur en haut
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * len(rows) + 0.9))
    y = np.arange(len(rows))
    x_right = max(r["ci95"][1] if r["kind"] == "dqn" else r["mean"] for r in rows)
    for yi, r in zip(y, rows):
        if r["kind"] == "dqn":
            ax.plot(r["ci95"], [yi, yi], color=BLUE, lw=2, zorder=2)
            ax.plot(r["mean"], yi, "o", color=BLUE, ms=6, mec="white", mew=1.5, zorder=3)
        else:
            ax.plot(r["mean"], yi, "D", color=REF, ms=5.5, mec="white", mew=1.2, zorder=3)
        ax.text(1.01, yi, fr(r["mean"], ".3f"), transform=ax.get_yaxis_transform(), va="center",
                fontsize=7.5, color=TEXT)
    ax.set_yticks(y, [r["config"] for r in rows])
    for lab, r in zip(ax.get_yticklabels(), rows):
        lab.set_color(TEXT_2 if r["kind"] == "ref" else TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("S final (moyenne des 5 dernières évaluations ; IC 95 % pour DQN, valeur exacte pour les heuristiques)")
    _save(fig, out, "scores")


def plot_effects(runs, out: Path, fpr=0.15):
    fams = [("final_S", "Effet sur S final"), ("overest", "Effet sur la surestimation finale")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True, gridspec_kw={"wspace": 0.75})
    for ax, (metric, title) in zip(axes, fams):
        rows = factorial_analysis(runs, metric, fpr)
        y = np.arange(len(rows))[::-1]
        s = SESOI[metric]
        ax.axvspan(-s, s, color=REF_SOFT, alpha=0.25, lw=0, zorder=0)
        ax.axvline(0, color=REF, lw=1, zorder=1)
        for yi, r in zip(y, rows):
            ax.plot(r["ci95"], [yi, yi], color=BLUE, lw=2, zorder=2)
            ax.plot(r["mean"], yi, "o", color=BLUE, ms=6, mec="white", mew=1.5, zorder=3)
            # décision à droite, hors de la zone de tracé
            ax.text(1.03, yi, r["decision"], transform=ax.get_yaxis_transform(), va="center",
                    fontsize=7.5, color=TEXT_2)
        ax.set_yticks(y, [r["effect"].replace(" x ", " × ") for r in rows])
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left")
        ax.text(0, -0.2, f"bande grise : |effet| ≤ {fr(s, 'g')} (négligeable)", transform=ax.transAxes,
                fontsize=7.5, color=TEXT_2)
        lo = min(min(r["ci95"][0] for r in rows), -s)
        hi = max(max(r["ci95"][1] for r in rows), s)
        pad = 0.06 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
    _save(fig, out, "effets")


def plot_h2(runs_main, runs_var, out: Path):
    """Effet du PER (moyenne, IC 95 %) pour chaque FPR disponible ; Δ de H2 en titre."""
    pts = []
    for fpr, runs in ((0.05, runs_var), (0.15, runs_main), (0.30, runs_var)):
        table = by_config_and_seed(runs, "final_S", fpr)
        if len(table) < 8:
            continue
        v = list(effect_per_seed(table, ("per",)).values())
        pts.append((fpr, float(np.mean(v)), bootstrap_ci(v)))
    h = h2_analysis(runs_var)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.axhspan(-SESOI["final_S"], SESOI["final_S"], color=REF_SOFT, alpha=0.25, lw=0)
    ax.axhline(0, color=REF, lw=1)
    xs = [p[0] for p in pts]
    ax.plot(xs, [p[1] for p in pts], color=BLUE, lw=1, alpha=0.6)
    for fpr, m, ci in pts:
        ax.plot([fpr, fpr], ci, color=BLUE, lw=2)
        ax.plot(fpr, m, "o", color=BLUE, ms=6, mec="white", mew=1.5)
    ax.set_xticks(xs, [f"{x:.2f}".replace(".", ",") for x in xs])
    ax.set_xlabel("taux de fausses alertes (FPR)")
    ax.set_ylabel("effet du PER sur S final")
    ax.set_title(f"H2 : Δ = {fr(h['mean'])}  IC95 [{fr(h['ci95'][0])} ; {fr(h['ci95'][1])}]  → {h['decision']}",
                 loc="left", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "h2")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("main_root", type=Path)
    ap.add_argument("--h2", type=Path, help="dossier de la campagne de variation")
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    ap.add_argument("--fpr", type=float, default=0.15)
    a = ap.parse_args(argv)

    runs = load_runs(a.main_root)
    heur = heuristic_scores(a.fpr)
    plot_curves(runs, a.out, a.fpr, best_heuristic=max(heur.values()))
    plot_scores(runs, a.out, a.fpr, heuristics=heur)
    plot_effects(runs, a.out, a.fpr)
    if a.h2:
        plot_h2(runs, load_runs(a.h2), a.out)
    print(f"Figures écrites dans {a.out}")


if __name__ == "__main__":
    main()
