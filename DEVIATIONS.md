# Écarts au protocole

Toute modification faite APRÈS le tag `protocol-v1` est notée ici, avec la date, la raison et son effet possible sur les résultats.

| Date | Écart | Raison | Effet attendu |
|---|---|---|---|
| 29/11/2026 | Python 3.11.16 (campagne principale) et 3.11.18 (campagne de variation), malgré des versions figées pour les bibliothèques | l'image de base `python:3.11-slim` n'était pas figée par son empreinte | aucun : aucun test ne compare des entraînements des deux machines (H1, H3, H4 sur la campagne principale, H2 sur la variation) ; numpy, scipy, torch et gymnasium identiques |
| 29/11/2026 | Correction de `write_csv` dans `analysis/stats.py` : la ligne H2 a deux colonnes de plus et `effects.csv` n'était pas écrit | erreur de programme découverte en ajoutant H2 | aucun : la règle de calcul ne change pas, les chiffres affichés étaient déjà justes ; un test a été ajouté |
| 29/11/2026 | Analyses exploratoires ajoutées après avoir vu les résultats : baisses de S (`analysis/exploratoire.py`) et plafond des politiques sans mémoire (`exact/memoryless.py`, état d'avancement n°3) | expliquer les baisses observées et l'écart à l'oracle | aucun sur les décisions : ces analyses ne remplacent ni la métrique principale ni les tests de H1 à H4 ; elles sont présentées à part, comme exploratoires |
