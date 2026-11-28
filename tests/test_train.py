"""Tests de la boucle d'entraînement (t6, t8, t11 de la liste de vérification)."""
import csv

import numpy as np
import pytest

from agent.config import DQNConfig
from train import done_flag, train

QUICK = dict(total_steps=1_200, eval_every=400, learning_starts=200, buffer_size=2_000,
             eps_decay_steps=600, target_update=200, mc_episodes=3, batch_size=32)


def test_done_flag_fin_reelle_seulement():
    """t6 : la troncature à l'horizon n'est pas une fin d'épisode pour la cible."""
    assert done_flag(terminated=True, truncated=False) == 1.0
    assert done_flag(terminated=False, truncated=True) == 0.0
    assert done_flag(terminated=False, truncated=False) == 0.0


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: v for k, v in r.items() if k != "wall_time"} for r in csv.DictReader(f)]


@pytest.mark.parametrize("flags", [{}, {"double": True, "dueling": True, "per": True}])
def test_meme_graine_meme_resultat(tmp_path, flags):
    """t11 : deux entraînements avec la même graine donnent des CSV identiques."""
    cfg = DQNConfig(seed=4, **flags, **QUICK)
    s1 = train(cfg, tmp_path / "a")
    s2 = train(cfg, tmp_path / "b")
    name = s1["run_id"]
    assert _rows(tmp_path / "a" / f"{name}_eval.csv") == _rows(tmp_path / "b" / f"{name}_eval.csv")
    assert _rows(tmp_path / "a" / f"{name}_episodes.csv") == _rows(tmp_path / "b" / f"{name}_episodes.csv")


def test_graines_differentes_resultats_differents(tmp_path):
    a = train(DQNConfig(seed=1, **QUICK), tmp_path / "a")
    b = train(DQNConfig(seed=2, **QUICK), tmp_path / "b")
    assert a["final_J"] != b["final_J"]


def test_fichiers_de_sortie(tmp_path):
    cfg = DQNConfig(seed=0, **QUICK)
    s = train(cfg, tmp_path)
    rows = _rows(tmp_path / f"{s['run_id']}_eval.csv")
    assert [int(r["step"]) for r in rows] == [0, 400, 800, 1200]      # départ + tous les eval_every
    assert rows[-1]["mc_return"] != "" and rows[0]["mc_return"] == ""   # Monte-Carlo à la fin seulement
    assert (tmp_path / f"{s['run_id']}_DONE").exists()
    assert np.isfinite(s["final_S"]) and s["final_S"] <= 1.0 + 1e-9    # l'oracle est une borne sup.


def test_alpha_incoherent_refuse(tmp_path):
    with pytest.raises(ValueError):
        train(DQNConfig(alpha=0.9, **QUICK), tmp_path)


# ---------------------------------------------------------------- campagnes
from run_campaign import build_jobs, ALL_FLAGS   # noqa: E402
from agent.config import FLAGS                   # noqa: E402


@pytest.mark.parametrize("campaign", ["main", "variation", "smoke"])
def test_configs_ne_different_que_par_les_options(campaign):
    """t9 : mêmes hyperparamètres et même budget de pas pour les 8 configurations."""
    jobs = build_jobs(campaign, DQNConfig.load("configs/base.json"))
    hp = {tuple(sorted(c.hyperparams().items())) for _, c in jobs}
    assert len(hp) == 1
    assert {tuple(getattr(c, f) for f in FLAGS) for _, c in jobs} == {tuple(d.values()) for d in ALL_FLAGS}


def test_taille_des_campagnes():
    base = DQNConfig.load("configs/base.json")
    assert len(build_jobs("main", base)) == 8 * 10
    assert len(build_jobs("variation", base)) == 8 * 10 * 2
    assert {c.fpr for _, c in build_jobs("variation", base)} == {0.05, 0.30}
    assert {c.seed for _, c in build_jobs("main", base)} == set(range(10))


def test_pilote_dqn_de_base_seulement_et_graines_pilotes():
    jobs = build_jobs("pilot", DQNConfig.load("configs/base.json"))
    assert all(c.name == "base" for _, c in jobs)
    assert {c.seed for _, c in jobs} == {900, 901, 902}
