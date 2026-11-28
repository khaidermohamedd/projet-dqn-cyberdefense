# Journal des contributions

Une ligne par jour et par membre (exigence de l'énoncé). Format : date · membre · ce qui a été fait · commit.

| Date | Membre | Travail | Commit |
|---|---|---|---|
| 28/11/2026 | A | Environnement (PDM explicite 769 états + Gymnasium), méthodes exactes (VI, Howard, PL, évaluateur), références, calibration, 26 tests. Code initial écrit avec l'aide d'un assistant IA. | premier commit |
| 28/11/2026 | Hatim | Agent DQN (réseau Q, mémoire de rejeu, réseau cible, ε-greedy) avec les options Double, Dueling et replay priorisé ; tests unitaires (dont convergence vers Q* sur l'exemple du TD2) ; boucle d'entraînement avec évaluation exacte et Monte-Carlo ; lancement des campagnes en parallèle ; Dockerfile ; brouillons de la note de cadrage et du protocole. | branche `hatim-ELAALGI` |
| 28/11/2026 | A | Relecture de la branche `hatim-ELAALGI` (60 tests OK, tableau du pilote recalculé depuis les CSV) ; précisions du protocole avant le tag (mesure de H1, familles de Holm, test de H2, SESOI, versions enregistrées) ; nom ajouté à la note de cadrage. | branche `hatim-ELAALGI` |
