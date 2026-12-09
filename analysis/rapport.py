"""Tableaux LaTeX et figure de synthèse du rapport, produits à partir des CSV bruts.

    python -m analysis.rapport results/raw/main results/raw/variation --out rapport/genere

Sorties (dans --out) :
  tab_configs.tex      S final par configuration aux trois FPR (moyenne, IC 95 %), références et plafond
  tab_effets.tex       les 7 effets sur S final et sur la surestimation (FPR 0,15), avec Holm et décision
  tab_variation.tex    effets principaux à chaque FPR, et H2
  tab_secondaires.tex  métriques secondaires à FPR 0,15 (aire sous la courbe, Monte-Carlo, base compromise…)
  bruit.pdf/.png       S final selon le FPR : 8 configurations, meilleure heuristique, plafond sans mémoire
  chiffres.txt         quelques nombres cités dans le texte (contrôle)
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from analysis.plots import BLUE, REF, REF_SOFT, ORDER, _save, heuristic_scores, plt
from analysis.stats import (FACTORS, bootstrap_ci, by_config_and_seed, config_table, effect_per_seed,
                            factorial_analysis, h2_analysis, load_runs, summarize)
from analysis.summary import load_eval

FPRS = (0.05, 0.15, 0.30)


def fr(x, nd=3, sign=False):
    """Nombre au format français pour LaTeX (virgule décimale, vrai signe moins)."""
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$").replace(".", "{,}")


def ci(c, nd=3, sign=False):
    return f"[{fr(c[0], nd, sign)}~; {fr(c[1], nd, sign)}]"


def pval(p):
    return "$<$\\,0{,}001" if p < 1e-3 else fr(p, 3)


def cfg_name(c):
    return "+".join(f for f, on in zip(FACTORS, c) if on) or "base"


def ceiling(path):
    try:
        with open(path, encoding="utf-8") as f:
            return {round(float(r["fpr"]), 2): float(r["S"]) for r in csv.DictReader(f)}
    except FileNotFoundError:
        return {}


def table_configs(runs, heur, ceil):
    stats = {fpr: {r["config"]: r for r in config_table(runs, "final_S", fpr)} for fpr in FPRS}
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Configuration & FPR $=0{,}05$ & FPR $=0{,}15$ & FPR $=0{,}30$ \\", r"\midrule"]
    for c in ORDER:
        cells = [f"{fr(stats[f][c]['mean'])} {ci(stats[f][c]['ci95'])}" for f in FPRS]
        lines.append(f"\\texttt{{{c}}} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append("Moyenne des 8 configurations & " + " & ".join(
        fr(np.mean([r["final_S"] for r in runs if abs(r["fpr"] - f) < 1e-9])) for f in FPRS) + r" \\")
    lines.append("Meilleure heuristique (exact) & " + " & ".join(fr(max(heur[f].values())) for f in FPRS) + r" \\")
    if ceil:
        lines.append(r"Plafond sans mémoire (borne inf.) & " + " & ".join(
            r"$\geq$\," + fr(ceil[round(f, 2)]) for f in FPRS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


DECISION = {"effet": "effet", "absence d'effet pratique": "nég.", "non concluant": "non concl."}


def table_effects(runs):
    lines = [r"\begin{tabular}{lrcrl}", r"\toprule",
             r"Effet & Estimation & IC 95 \% & $p$ (Holm) & Décision \\"]
    for metric, title, nd in (("final_S", "S final (H3, H4)", 3), ("overest", "Surestimation finale (H1)", 2)):
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\emph{{{title}}}}} \\"]
        for r in factorial_analysis(runs, metric, 0.15):
            name = r["effect"].replace(" x ", r" $\times$ ")
            lines.append(f"{name} & {fr(r['mean'], nd, True)} & {ci(r['ci95'], nd, True)} & "
                         f"{pval(r['p_holm'])} & {DECISION[r['decision']]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_variation(runs):
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Effet principal sur S final & FPR $=0{,}05$ & FPR $=0{,}15$ & FPR $=0{,}30$ \\", r"\midrule"]
    for eff in (("double",), ("dueling",), ("per",)):
        cells = []
        for f in FPRS:
            v = list(effect_per_seed(by_config_and_seed(runs, "final_S", f), eff).values())
            s = summarize(v)
            cells.append(f"{fr(s['mean'], 3, True)} {ci(s['ci95'], 3, True)}")
        lines.append(f"{eff[0]} & " + " & ".join(cells) + r" \\")
    h = h2_analysis([r for r in runs if abs(r["fpr"] - 0.15) > 1e-9])
    lines += [r"\midrule",
              rf"\multicolumn{{4}}{{l}}{{H2 : $\Delta$ = effet du PER à 0{{,}}05 $-$ effet du PER à 0{{,}}30 = "
              rf"{fr(h['mean'], 3, True)}, IC 95 \% {ci(h['ci95'], 3, True)}, $p$ = {fr(h['p'], 2)}}} \\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines), h


def secondary(runs_root, fpr=0.15):
    """Métriques secondaires par configuration (moyennes sur les graines)."""
    rows = {}
    for p in sorted(Path(runs_root).rglob("*_eval.csv")):
        ev = load_eval(p)
        if abs(float(ev[0]["fpr"]) - fpr) > 1e-9:
            continue
        S = np.array([float(r["S_exact"]) for r in ev])
        last = ev[-1]
        rows.setdefault(ev[0]["config"], []).append({
            "auc": S[1:].mean(), "J": np.mean([float(r["J_exact"]) for r in ev[-5:]]),
            "J_last": float(last["J_exact"]), "mc": float(last["mc_return"]),
            "db": float(last["db_compromised_rate"]), "iso": float(last["mean_isolated"]),
            "time": float(last["wall_time"])})
    return rows


def table_secondary(sec):
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Configuration & Aire sous la courbe & $J$ exact (dernier point) & Retour MC & "
             r"Base compromise & Hôtes isolés \\", r"\midrule"]
    for c in ORDER:
        rs = sec[c]
        m = {k: np.mean([r[k] for r in rs]) for k in rs[0]}
        lines.append(f"\\texttt{{{c}}} & {fr(m['auc'])} & {fr(m['J_last'], 2)} & {fr(m['mc'], 2)} & "
                     f"{fr(100 * m['db'], 0)}~\\% & {fr(m['iso'], 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def plot_noise(runs, heur, ceil, out: Path):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    xs = np.array(FPRS)
    for c in ORDER:
        y = [np.mean([r["final_S"] for r in runs if r["config"] == c and abs(r["fpr"] - f) < 1e-9]) for f in FPRS]
        ax.plot(xs, y, "o", color=BLUE, ms=3.5, alpha=0.55, zorder=3)
    mean = [np.mean([r["final_S"] for r in runs if abs(r["fpr"] - f) < 1e-9]) for f in FPRS]
    ax.plot(xs, mean, color=BLUE, lw=2, zorder=4)
    ax.plot(xs, [max(heur[f].values()) for f in FPRS], color=REF, lw=1.2, ls=(0, (4, 3)), marker="D", ms=4)
    if ceil:
        ax.plot(xs, [ceil[round(f, 2)] for f in FPRS], color="#191919", lw=1.2, marker="^", ms=5)
    ax.set_xticks(xs, [f"{x:.2f}".replace(".", ",") for x in xs])
    ax.set_xlabel("taux de fausses alertes (FPR)")
    ax.set_ylabel("S final")
    ax.set_ylim(0.2, 0.9)
    ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([], [], color="#191919", lw=1.2, marker="^", ms=5,
                          label="meilleure politique sans mémoire trouvée"),
               plt.Line2D([], [], color=BLUE, lw=2, marker="o", ms=3.5,
                          label="DQN : 8 configurations (points) et leur moyenne"),
               plt.Line2D([], [], color=REF, lw=1.2, ls=(0, (4, 3)), marker="D", ms=4,
                          label="meilleure heuristique")]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower left")
    _save(fig, out, "bruit")


def exact_horizon(model, f, horizon=100):
    """Pour une stratégie f ∈ F_S : P(base compromise avant `horizon`) = [μᵀ P(f)^horizon]_terminal
    et valeur actualisée tronquée Σ_{t<horizon} α^t μᵀ P(f)^t R(f) (comparable au retour Monte-Carlo)."""
    Pf = sum(model.P[a].multiply(f[:, [a]]) for a in range(model.n_actions)).tocsr()
    Rf = (f * model.R).sum(axis=1)
    d, value = model.mu.copy(), 0.0
    for t in range(horizon):
        value += model.alpha ** t * float(d @ Rf)
        d = Pf.T @ d
    return float(d[model.terminal]), value


def controls(fprs=FPRS, ceiling_dir=Path("results/analysis")):
    """Contrôles cités dans le rapport : probabilité exacte que la base soit compromise avant 100 pas."""
    from baselines.heuristics import BASELINES
    from env import CyberDefenseEnv
    from exact import ExactEvaluator
    lines = []
    for fpr in fprs:
        model = CyberDefenseEnv(fpr=fpr).model
        ev = ExactEvaluator(model)
        O = np.asarray(model.O)
        f_oracle = np.eye(model.n_actions)[ev.policy_oracle]
        p_db, _ = exact_horizon(model, f_oracle)
        lines.append(f"FPR {fpr}: oracle P(base compromise avant 100 pas) = {100 * p_db:.1f} %")
        pols = {"restaurer_sur_alerte": BASELINES["restaurer_sur_alerte"]().argmax(axis=1)}
        pc = ceiling_dir / f"plafond_pi_fpr{fpr:.2f}.npy"
        if pc.exists():
            pols["plafond_sans_memoire"] = np.load(pc)
        for name, pi in pols.items():
            f = O @ np.eye(model.n_actions)[pi]
            p_db, j100 = exact_horizon(model, f)
            lines.append(f"  {name}: base compromise avant 100 pas (exact) {100 * p_db:.1f} %, "
                         f"J tronque a 100 pas (exact) {j100:.3f}")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("main_root", type=Path)
    ap.add_argument("variation_root", type=Path)
    ap.add_argument("--ceiling", type=Path, default=Path("results/analysis/plafond_sans_memoire.csv"))
    ap.add_argument("--out", type=Path, default=Path("rapport/genere"))
    a = ap.parse_args(argv)

    runs = load_runs(a.main_root) + load_runs(a.variation_root)
    heur = {f: heuristic_scores(f) for f in FPRS}
    ceil = ceiling(a.ceiling)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tab_configs.tex").write_text(table_configs(runs, heur, ceil), encoding="utf-8")
    (a.out / "tab_effets.tex").write_text(table_effects(runs), encoding="utf-8")
    tv, h = table_variation(runs)
    (a.out / "tab_variation.tex").write_text(tv, encoding="utf-8")
    sec = {f: {**secondary(a.main_root, f), **secondary(a.variation_root, f)} for f in FPRS}
    (a.out / "tab_secondaires.tex").write_text(table_secondary(sec[0.15]), encoding="utf-8")
    plot_noise(runs, heur, ceil, a.out)

    # Nombres cités dans le texte (pour contrôle)
    lines = []
    for f in FPRS:
        allr = [r for c in sec[f].values() for r in c]
        diff = np.array([r["J_last"] - r["mc"] for r in allr])
        lines.append(f"FPR {f}: runs {len(allr)}, base compromise {100 * np.mean([r['db'] for r in allr]):.1f} %, "
                     f"hotes isoles {np.mean([r['iso'] for r in allr]):.3f}, J_exact - MC moyenne {diff.mean():+.3f} "
                     f"(ecart-type {diff.std():.3f}), duree moyenne {np.mean([r['time'] for r in allr]):.0f} s, "
                     f"calcul total {sum(r['time'] for r in allr) / 3600:.1f} h")
        lines.append(f"  heuristiques {', '.join(f'{k} {v:.3f}' for k, v in heur[f].items())}")
    lines.append(f"H2 {h['mean']:+.4f} IC95 {h['ci95']} p {h['p']:.4f} {h['decision']}")
    s0 = np.mean([r["S_curve"][0] for r in runs])
    lines.append(f"S au pas 0 (reseau non entraine), moyenne sur 240 runs : {s0:.3f}")
    lines += controls()
    (a.out / "chiffres.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Sorties écrites dans {a.out}")


if __name__ == "__main__":
    main()
