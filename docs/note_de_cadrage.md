# Note de cadrage — Améliorations de DQN pour la cyberdéfense

**Équipe :** Hatim ELAALGI · KHAIDER Mohamed — **Date :** fin de la semaine 1

## 1. Question de recherche
Parmi les trois améliorations de DQN — Double DQN, architecture Dueling, replay priorisé (PER) — lesquelles
améliorent réellement un agent qui défend un réseau simulé à partir d'alertes bruitées, seules ou combinées ?
**Leur effet change-t-il quand le taux de fausses alertes augmente ?**

Hypothèses (fixées avant toute expérience) : **H1** Double DQN réduit la surestimation des valeurs Q ;
**H2** l'apport du PER diminue quand le taux de fausses alertes augmente (le PER rejoue en priorité les
transitions à forte erreur, donc aussi le bruit) ; **H3** Dueling aide car beaucoup des 16 actions ont des
valeurs proches ; **H4** les effets ne sont pas additifs (au moins une interaction non nulle).
Un résultat nul ou négatif sera présenté comme tel.

## 2. Variation choisie
1. **Évaluation exacte par les méthodes du cours.** L'environnement est aussi écrit comme un PDM explicite
   (E, A, P, R) de 769 états, résolu exactement par itération sur les valeurs, sur les politiques et
   programmation linéaire (les trois doivent concorder). Un agent qui ne voit que l'observation courante induit
   une stratégie stationnaire randomisée f ∈ F_S, f(i,a) = Σ_o O(o|i)·1[π(o)=a] ; sa valeur est donc
   calculée exactement par V^α(f) = (I − αP(f))⁻¹R(f). On obtient pour chaque agent un score exact
   S = (J − J_aléatoire)/(J_oracle − J_aléatoire) et une mesure exacte de la surestimation, sans bruit d'évaluation.
2. **Balayage du bruit des alertes :** le plan 2³ complet est répété pour un taux de fausses alertes
   FPR ∈ {0,05 ; 0,15 ; 0,30} (taux de vraies détections fixé à 0,90).

## 3. Protocole prévu
| Élément | Choix |
|---|---|
| Environnement | 5 hôtes (serveur web, 2 postes, serveur de fichiers, base de données critique) ; statuts vulnérable / patché / compromis / isolé ; propagation stochastique sur le graphe ; 16 actions (isoler, restaurer, patcher × 5 hôtes, attendre) ; observation = 10 bits (alerte, isolé) ; récompense = −(coût des hôtes compromis + coût de disponibilité des hôtes isolés + coût des actions), −20 et fin réelle si la base est compromise ; α = 0,95 ; horizon 100 pas (troncature) |
| Références | aléatoire, « restaurer tout hôte en alerte », « isoler puis restaurer », « patch aléatoire + restaurer », oracle (état complet). Calibration (FPR 0,15) : S = 0,34 à 0,56 pour les heuristiques |
| Agent | DQN implémenté en PyTorch : réseau MLP 2×128, mémoire de rejeu, réseau cible, ε-greedy ; options Double, Dueling, PER activables indépendamment |
| Plan d'expérience | 2³ = 8 configurations, **mêmes hyperparamètres partout** (choisis par un pilote sur DQN de base, graines 900–902 non réutilisées), **10 graines** (0–9) par configuration et par FPR : 80 entraînements à FPR 0,15 + 160 pour la variation, 150 000 pas chacun |
| Évaluation | politique gloutonne (ε = 0) évaluée exactement tous les 5 000 pas ; à la fin, 100 épisodes Monte-Carlo sur un environnement d'évaluation séparé (graines 10 000+) |
| Analyse | courbes moyennes avec bande d'IC à 95 % ; tableau des scores finaux avec IC bootstrap ; effet de chaque composant et interactions en contrastes appariés par graine, correction de Holm ; test d'équivalence (TOST) pour conclure à une absence d'effet ; comparaison aux références |
| Garde-fous | protocole figé (tag git `protocol-v1`) avant les campagnes ; tout écart noté dans `DEVIATIONS.md` ; tests automatiques de chaque composant ; graines fixées et résultats bruts (CSV) versionnés ; environnement Docker |

## 4. Répartition des tâches
| | Hatim ELAALGI | KHAIDER Mohamed |
|---|---|---|
| Code | agent DQN et ses 3 options, mémoire priorisée, boucle d'entraînement, campagnes, analyse statistique | environnement, modèle exact, itération valeurs/politiques, PL, évaluateur exact, références |
| Expériences | campagne principale (FPR 0,15) | campagne de variation (FPR 0,05 et 0,30) |
| Rapport | algorithmes, protocole, résultats | contexte, travaux connexes, environnement, lien avec le cours |
| Commun | discussion, limites, conclusion, article, soutenance (chacun présente sa partie), journal des contributions | |

**Calendrier :** semaine 1 construction et tests, gel du protocole ; semaine 2 campagnes et analyse ;
semaine 3 rapport, article et soutenance.
