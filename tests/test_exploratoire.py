"""Les mesures de baisse retrouvent ce qu'on a mis dans des courbes factices."""
import numpy as np
import pytest

from analysis.exploratoire import drops, early_dip

STEPS = np.arange(0, 150_001, 5_000)


def run(curve, fpr=0.15):
    return {"fpr": fpr, "steps": STEPS, "S_curve": curve, "final_S": float(curve[-5:].mean())}


def test_creux_de_debut():
    m = np.full(len(STEPS), 0.6)
    m[(STEPS > 0) & (STEPS < 10_000)] = 0.3
    m[STEPS == 10_000] = 0.55
    m[(STEPS > 10_000) & (STEPS < 25_000)] = 0.5
    m[STEPS == 25_000] = 0.45                       # pic 0,55 à 10k puis creux 0,45 à 25k, remontée à 0,6
    dip, a, b = early_dip(STEPS, m)
    assert dip == pytest.approx(0.10) and (a, b) == (10_000, 25_000)


def test_oscillation_sans_tendance():
    """Une courbe plate qui oscille : pas de tendance, mais un pic au-dessus du niveau final."""
    osc = 0.6 + 0.05 * np.where(np.arange(len(STEPS)) % 2, 1.0, -1.0)
    d = drops([run(osc)] * 10, 0.15, best_heuristic=0.62)
    assert d["tendance_fin"] == pytest.approx(0.0, abs=0.02)
    assert d["max_moins_moy"] > 0.04 and d["pic_moins_final"] > 0.04
    assert d["sous_heuristique"] == 10


def test_vraie_degradation():
    """Une courbe qui baisse en fin d'entraînement donne une tendance négative."""
    c = np.where(STEPS < 100_000, 0.7, 0.7 - (STEPS - 100_000) / 1e6)
    assert drops([run(c)] * 10, 0.15)["tendance_fin"] < -0.02
