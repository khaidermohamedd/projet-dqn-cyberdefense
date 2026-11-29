"""Les figures se construisent à partir de runs (factices ici) sans erreur."""
import itertools

import numpy as np

from analysis import plots

FLAGS = ("double", "dueling", "per")


def fake_runs(fpr, per_effect=0.0, seeds=range(10)):
    rng = np.random.default_rng(int(fpr * 100))
    steps = np.arange(0, 150_001, 5_000)
    runs = []
    for c in itertools.product([0, 1], repeat=3):
        name = "+".join(f for f, on in zip(FLAGS, c) if on) or "base"
        for s in seeds:
            final = 0.55 + 0.03 * c[1] + per_effect * (c[2] - 0.5) + 0.03 * rng.normal()
            curve = final * (1 - np.exp(-steps / 30_000)) + 0.02 * rng.normal(size=len(steps))
            runs.append({"config": name, "fpr": fpr, "seed": s, "double": c[0], "dueling": c[1],
                         "per": c[2], "final_S": final, "overest": 8 - 3 * c[0] + rng.normal(),
                         "steps": steps, "S_curve": curve})
    return runs


def test_toutes_les_figures(tmp_path):
    main = fake_runs(0.15)
    var = fake_runs(0.05, per_effect=0.06) + fake_runs(0.30, per_effect=-0.04)
    heur = {"restaurer_sur_alerte": 0.53, "isoler_puis_restaurer": 0.34, "patch_aleatoire_restaurer": 0.56}
    plots.plot_curves(main, tmp_path, best_heuristic=0.56)
    plots.plot_scores(main, tmp_path, heuristics=heur)
    plots.plot_effects(main, tmp_path)
    plots.plot_h2(main, var, tmp_path)
    for name in ("courbes", "scores", "effets", "h2"):
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000
        assert (tmp_path / f"{name}.pdf").exists()
