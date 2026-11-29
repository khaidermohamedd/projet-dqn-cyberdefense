"""Tests de l'analyse statistique sur des données synthétiques dont on connaît les effets."""
import itertools

import numpy as np
import pytest

from analysis.stats import (EFFECTS, bootstrap_ci, decide, effect_per_seed, factorial_analysis,
                            h2_analysis, holm, sign, wilcoxon_p)

CONFIGS = list(itertools.product([0, 1], repeat=3))       # (double, dueling, per)


def synthetic_runs(fpr=0.15, seeds=range(10), effects=None, noise=0.0, metric="final_S", rng_seed=0):
    """Runs factices : y = 0.5 + somme_e (beta_e / 2) * signe_e(config) + bruit (effet du plan = beta_e)."""
    effects = effects or {}
    rng = np.random.default_rng(rng_seed)
    runs = []
    for c in CONFIGS:
        for s in seeds:
            y = 0.5 + sum(b / 2 * sign(c, e) for e, b in effects.items()) + noise * rng.normal()
            runs.append({"config": "x", "fpr": fpr, "seed": s, "double": c[0], "dueling": c[1],
                         "per": c[2], metric: y, "final_S": y if metric == "final_S" else 0.5})
    return runs


def test_sept_effets():
    assert len(EFFECTS) == 7 and ("double",) in EFFECTS and ("double", "dueling", "per") in EFFECTS


def test_effets_retrouves_exactement():
    """Sans bruit, chaque effet estimé vaut exactement l'effet injecté (les autres valent 0)."""
    planted = {("double",): 0.10, ("per",): -0.06, ("dueling", "per"): 0.04}
    rows = factorial_analysis(synthetic_runs(effects=planted), "final_S")
    got = {tuple(r["effect"].split(" x ")): r["mean"] for r in rows}
    for e in EFFECTS:
        assert got[e] == pytest.approx(planted.get(e, 0.0), abs=1e-12)


def test_effet_par_graine_apparie():
    table = {c: {0: 1.0 if c[0] else 0.0, 1: 2.0 if c[0] else 0.0} for c in CONFIGS}
    assert effect_per_seed(table, ("double",)) == {0: 1.0, 1: 2.0}
    with pytest.raises(ValueError):
        effect_per_seed({c: {0: 0.0} for c in CONFIGS[:7]}, ("double",))   # config manquante


def test_holm_cas_connu():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(holm([0.5, 0.001]), [0.5, 0.002])
    assert (holm(np.random.default_rng(0).random(7)) <= 1.0).all()


def test_wilcoxon_exact_n10():
    """Avec n = 10 et toutes les différences du même signe, p exact bilatéral = 2 / 2^10."""
    assert wilcoxon_p(np.arange(1, 11)) == pytest.approx(2 / 1024)
    assert wilcoxon_p(np.zeros(10)) == 1.0


def test_bootstrap_ic_contient_la_moyenne_et_reproductible():
    v = np.random.default_rng(1).normal(0.3, 0.1, size=10)
    lo, hi = bootstrap_ci(v)
    assert lo < v.mean() < hi
    assert bootstrap_ci(v) == (lo, hi)
    lo90, hi90 = bootstrap_ci(v, 0.90)
    assert lo <= lo90 and hi90 <= hi                           # IC 90 % plus étroit


def test_regle_de_decision():
    assert decide((0.02, 0.08), (0.03, 0.07), p=0.01, sesoi=0.05) == "effet"
    assert decide((0.02, 0.08), (0.03, 0.07), p=0.20, sesoi=0.05) == "non concluant"   # IC ok mais p non
    assert decide((-0.03, 0.03), (-0.02, 0.02), p=0.80, sesoi=0.05) == "absence d'effet pratique"
    assert decide((-0.09, 0.03), (-0.07, 0.02), p=0.40, sesoi=0.05) == "non concluant"


def test_detection_avec_bruit():
    """Un gros effet (0,15) est détecté malgré le bruit ; un effet nul n'est pas déclaré « effet »."""
    rows = factorial_analysis(synthetic_runs(effects={("dueling",): 0.15}, noise=0.03), "final_S")
    d = {r["effect"]: r for r in rows}
    assert d["dueling"]["decision"] == "effet"
    assert all(r["decision"] != "effet" for k, r in d.items() if k != "dueling")


def test_csv_effets_avec_h2(tmp_path):
    """La ligne H2 a des colonnes en plus : le CSV doit les garder (et rester lisible)."""
    import csv
    from analysis.stats import write_csv
    runs = synthetic_runs(0.05, effects={("per",): 0.10}) + synthetic_runs(0.30)
    rows = factorial_analysis(synthetic_runs(), "final_S") + [h2_analysis(runs)]
    write_csv(rows, tmp_path / "effects.csv")
    back = list(csv.DictReader(open(tmp_path / "effects.csv", encoding="utf-8")))
    assert len(back) == 8 and back[-1]["per_effect_fpr005"] != "" and back[0]["per_effect_fpr005"] == ""


def test_h2_delta_apparie():
    """PER vaut +0,10 à FPR 0,05 et -0,04 à FPR 0,30 : Δ = 0,14 pour chaque graine."""
    runs = synthetic_runs(0.05, effects={("per",): 0.10}) + synthetic_runs(0.30, effects={("per",): -0.04})
    h = h2_analysis(runs)
    assert h["mean"] == pytest.approx(0.14)
    assert h["per_effect_fpr005"] == pytest.approx(0.10) and h["per_effect_fpr030"] == pytest.approx(-0.04)
    assert h["p_holm"] == h["p"]                               # test unique : pas de correction
