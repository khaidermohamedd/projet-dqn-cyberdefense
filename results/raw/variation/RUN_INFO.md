# Provenance de la campagne de variation

- Tag : protocol-v1
- Commit : 223ced1ff7c1179c2abb626982d7851d0badad06
- Image Docker : dqn-cyber (sha256:7c9c2481f9cff9513ab3d8ffb8a64a18053eafb3a547da02af057eec159036dc), construite au tag
- Versions dans l'image : Python 3.11.18, torch 2.15.0+cpu, numpy 2.4.6, scipy 1.17.1, gymnasium 1.4.0
- Machine : Intel Core i7-10700K (8 cœurs, 16 fils), 14 processus en parallèle
- Lancement : 2026-11-29 00:36
- Commande : docker run -d --name variation -v <projet>:/work dqn-cyber python run_campaign.py variation

L'image ne contient pas git : le champ git_commit des <run>_config.json vaut « inconnu ».
Le commit ci-dessus est celui du tag, à partir duquel tous les runs ont été lancés.

## Interruption et reprise

- 29/11/2026 à 01:40 : Docker Desktop a été quitté (arrêt propre, pas une erreur du code). 64 runs étaient
  terminés (fichier `_DONE`) ; les 14 runs en cours ont été interrompus.
- 29/11/2026 : reprise avec la même commande, depuis le même commit (tag protocol-v1) et la même image
  (sha256:7c9c2481…), dans un conteneur nommé `variation2` : « 160 entraînements, 64 déjà faits, 96 à lancer ».
  Les 14 runs interrompus ont été refaits depuis le début avec la même graine : chaque run est déterministe,
  donc le résultat est le même que sans interruption. Aucun run n'est écarté.
- Journaux : `results/variation_log_partie1.txt` (64 runs) et `results/variation_log_partie2.txt` (96 runs).
