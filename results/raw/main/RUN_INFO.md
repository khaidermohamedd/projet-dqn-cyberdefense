# Campagne principale — conditions d'exécution

| Élément | Valeur |
|---|---|
| Campagne | `python run_campaign.py main --workers 10` (8 configurations × graines 0–9, FPR 0,15 → 80 entraînements) |
| Code | tag `protocol-v1`, commit `223ced1` (copie de travail `git worktree` sur le tag, aucune modification) |
| Image Docker | `dqn-cyber:protocol-v1`, ID `sha256:775a5a0a2e9cbebf7a78ee8e90bffb6aa2f869147555d346bb0a0353e088b362`, construite au tag |
| Versions (dans l'image) | Python 3.11.16, torch 2.15.0+cpu, numpy 2.4.6, scipy 1.17.1, gymnasium 1.4.0 |
| Tests avant lancement | 60/60 dans l'image |
| Machine | HP Pavilion Gaming 16, Intel Core i7-10750H (6 cœurs / 12 threads, 2,6 GHz), 15,8 Go de RAM, Windows 11 Professionnel 10.0.26300 ; Docker Desktop 29.7.2 (VM : 12 CPU, 7,6 Go) |
| Lancement | 29/11/2026 à 00:59 |
| Opérateur | Hatim ELAALGI |

Remarque : l'image ne contient pas git, donc `git_commit` vaut « inconnu » dans les `<run>_config.json` ;
le commit exact est celui du tag ci-dessus. Python 3.11.16 ici contre 3.11.18 pour la campagne de variation
(l'image de base `python:3.11-slim` n'est pas figée). Sans conséquence sur les tests pré-enregistrés :
H1, H3 et H4 n'utilisent que cette campagne, et H2 n'utilise que la campagne de variation (FPR 0,05 et 0,30,
même machine) ; aucun test ne compare des runs des deux machines.
