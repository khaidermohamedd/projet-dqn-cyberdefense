"""Journalisation des résultats BRUTS (livrable de l'énoncé : pas seulement les figures).

Deux fichiers CSV par entraînement :
  <run>_eval.csv     une ligne par point d'évaluation (format du contrat §7)
  <run>_episodes.csv une ligne par épisode d'entraînement (retour, longueur, fin réelle ?)
plus <run>_config.json : configuration complète et version du code (commit git).
"""
import csv
import json
import math
import platform
import subprocess
from pathlib import Path

# Colonnes du contrat d'interface (§7 du plan) — l'ordre est figé
EVAL_COLUMNS = ["run_id", "config", "double", "dueling", "per", "fpr", "seed", "step",
                "S_exact", "J_exact", "overest", "mc_return", "db_compromised_rate",
                "mean_isolated", "loss", "epsilon", "wall_time"]
EPISODE_COLUMNS = ["run_id", "episode", "step", "return", "length", "terminated"]


def run_id(cfg) -> str:
    """Identifiant unique et lisible : <config>_fpr<0.15>_s<graine>."""
    return f"{cfg.name}_fpr{cfg.fpr:.2f}_s{cfg.seed}"


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5)
        return out.stdout.strip() or "inconnu"
    except Exception:
        return "inconnu"


def versions() -> dict:
    """Versions des bibliothèques qui influencent les nombres (les deux machines doivent concorder)."""
    import numpy
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__}


class _CsvFile:
    def __init__(self, path: Path, columns):
        self.columns = columns
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=columns)
        self.w.writeheader()

    def write(self, row: dict):
        clean = {}
        for k in self.columns:
            v = row.get(k, "")
            if isinstance(v, float) and math.isnan(v):
                v = ""                              # case vide plutôt que « nan »
            clean[k] = v
        self.w.writerow(clean)
        self.f.flush()                              # rien n'est perdu si le run plante

    def close(self):
        self.f.close()


class RunLogger:
    def __init__(self, cfg, out_dir):
        self.cfg = cfg
        self.id = run_id(cfg)
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {"run_id": self.id, "git_commit": git_commit(), "versions": versions(),
                "config": cfg.to_dict()}
        (self.dir / f"{self.id}_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.eval = _CsvFile(self.dir / f"{self.id}_eval.csv", EVAL_COLUMNS)
        self.episodes = _CsvFile(self.dir / f"{self.id}_episodes.csv", EPISODE_COLUMNS)

    def _base(self):
        c = self.cfg
        return {"run_id": self.id, "config": c.name, "double": int(c.double),
                "dueling": int(c.dueling), "per": int(c.per), "fpr": c.fpr, "seed": c.seed}

    def log_eval(self, **row):
        self.eval.write({**self._base(), **row})

    def log_episode(self, **row):
        self.episodes.write({"run_id": self.id, **row})

    def close(self):
        self.eval.close()
        self.episodes.close()

    @property
    def done_marker(self) -> Path:
        """Fichier écrit à la toute fin : un run sans ce fichier est à relancer."""
        return self.dir / f"{self.id}_DONE"
