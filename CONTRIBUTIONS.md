# Journal des contributions

Une ligne par jour et par membre (exigence de l'énoncé). Format : date · membre · ce qui a été fait · commit.

| Date | Membre | Travail | Commit |
|---|---|---|---|
| 28/11/2026 | A | Environnement (PDM explicite 769 états + Gymnasium), méthodes exactes (VI, Howard, PL, évaluateur), références, calibration, 26 tests. Code initial écrit avec l'aide d'un assistant IA. | premier commit |
| 28/11/2026 | Hatim | Agent DQN (réseau Q, mémoire de rejeu, réseau cible, ε-greedy) avec les options Double, Dueling et replay priorisé ; tests unitaires (dont convergence vers Q* sur l'exemple du TD2) ; boucle d'entraînement avec évaluation exacte et Monte-Carlo ; lancement des campagnes en parallèle ; Dockerfile ; brouillons de la note de cadrage et du protocole. | branche `hatim-ELAALGI` |
| 28/11/2026 | A | Relecture de la branche `hatim-ELAALGI` (60 tests OK, tableau du pilote recalculé depuis les CSV) ; précisions du protocole avant le tag (mesure de H1, familles de Holm, test de H2, SESOI, versions enregistrées) ; nom ajouté à la note de cadrage. | branche `hatim-ELAALGI` |
| 29/11/2026 | Hatim | Campagne principale (80 entraînements, FPR 0,15, aucun échec) dans l'image Docker, sur une copie du tag `protocol-v1` ; conditions notées dans `RUN_INFO.md`. Analyse statistique `analysis/stats.py` (IC bootstrap, effets factoriels appariés, Wilcoxon exact, Holm, TOST, H2) et figures `analysis/plots.py`, avec tests sur données synthétiques ; résultats H1, H3, H4. Relecture de la PR #4 (160 entraînements vérifiés, H2 recalculé à l'identique) et fusion. Analyse exploratoire des baisses de S (`analysis/exploratoire.py`, avec tests) et `docs/baisses_et_resultats_negatifs.md` ; correction de l'écriture de `effects.csv` ; section « Reproduire les résultats » du README ; test de relance depuis un clone neuf (résultats identiques). | PR #3, branche `hatim-ELAALGI` |
