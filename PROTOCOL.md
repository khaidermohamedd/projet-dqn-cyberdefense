# Protocole expérimental (pré-enregistré)

> Statut : **brouillon**. Les hyperparamètres de la section 4 sont fixés par le pilote (section 5), puis tout ce
> document est figé par le tag git `protocol-v1` **avant** les campagnes principales. Toute modification
> ultérieure est notée dans `DEVIATIONS.md` (date, raison, effet attendu) et signalée dans le rapport.

## 1. Question et hypothèses
Parmi Double DQN, Dueling et le replay priorisé (PER), lesquelles améliorent DQN sur la tâche de
cyberdéfense, seules ou combinées, et l'effet dépend-il du taux de fausses alertes (FPR) ?

| | Hypothèse | Mesure | Test |
|---|---|---|---|
| H1 | Double réduit la surestimation exacte | effet principal de `double` sur la surestimation finale (FPR 0,15) | contraste apparié, IC bootstrap, Holm (famille « surestimation ») |
| H2 | l'effet du PER diminue quand le FPR augmente | interaction PER × FPR sur S final | Δ = effet du PER à FPR 0,05 − effet du PER à FPR 0,30, apparié par graine, IC bootstrap ; test unique (pas de Holm) |
| H3 | Dueling améliore S final | effet principal de `dueling` sur S final (FPR 0,15) | contraste apparié, IC bootstrap, Holm (famille « S final ») |
| H4 | au moins une interaction d'ordre 2 non nulle | 3 interactions d'ordre 2 sur S final (FPR 0,15) | contrastes appariés, Holm (famille « S final ») |

Les hypothèses sont bilatérales : un effet négatif est rapporté comme tel.
Familles pour la correction de Holm (campagne principale) : les 7 effets factoriels sur S final (H3, H4) ;
les 7 effets factoriels sur la surestimation finale (H1). H2 porte sur la campagne de variation et forme un test
à lui seul.

## 2. Environnement (figé, voir `env/params.py`)
5 hôtes, 769 états, 16 actions, observation de 10 bits ; p_inf = 0,15, κ = 0,2, p_dec = 0,05,
p_ext = 0,10, p_phish = 0,05 ; TPR = 0,90 ; coûts : compromis 1 (H4 : 2), isolé 0,5 par pas, restaurer 1,
patcher 0,2, base compromise 20 (fin réelle) ; α = 0,95 ; horizon 100. Calibration (S exact des heuristiques
à FPR 0,15) : 0,34 à 0,56.

## 3. Configurations et graines
- 2³ = 8 configurations : toutes les combinaisons de `double`, `dueling`, `per`.
- Campagne principale : FPR = 0,15, graines 0–9 → 80 entraînements.
- Campagne de variation : FPR ∈ {0,05 ; 0,30}, graines 0–9 → 160 entraînements.
- Machines : campagne principale chez Hatim ELAALGI, campagne de variation chez KHAIDER Mohamed.
- Graine d'entraînement s → sous-graines indépendantes pour l'environnement, l'agent et la mémoire
  (`agent/seeding.py`). Mêmes graines pour toutes les configurations (plan apparié).

## 4. Hyperparamètres communs (identiques pour les 8 configurations)
Voir `configs/base.json` (fixé par le pilote, section 5) : MLP 2×128 ReLU, Adam η = 2,5·10⁻⁴, lot 64,
perte de Huber, norme du gradient ≤ 10, mémoire 50 000, 1 000 pas de remplissage, une mise à jour par pas,
réseau cible recopié tous les 1 000 pas, ε de 1 à 0,05 en 50 000 pas, budget 150 000 pas.
PER : ω = 0,6, β de 0,4 à 1 (linéaire sur le budget), poids normalisés par le maximum du lot.
Dueling : même torse, têtes linéaires V et A, Q = V + A − moyenne(A) (+129 paramètres).

## 5. Pilote (choix des hyperparamètres)
DQN de base uniquement, FPR 0,15, graines 900–902 (jamais réutilisées), réglages de `configs/pilot.json`.
Critère : S final moyen ; en cas d'écart < 0,02, l'aire sous la courbe de S départage. Le réglage retenu
remplace `configs/base.json` avant le tag.

**Résultat du pilote** (`python -m analysis.summary results/raw/pilot --by-dir`, 3 graines par réglage) :

| Réglage | S final moyen | Aire sous la courbe de S |
|---|---|---|
| η = 2,5·10⁻⁴, cible / 1000 pas | **0,588** | **0,562** |
| η = 5·10⁻⁴, cible / 1000 pas | 0,568 | 0,530 |
| η = 5·10⁻⁴, cible / 500 pas | 0,540 | 0,533 |
| η = 10⁻³, cible / 1000 pas | 0,529 | 0,513 |

Écart entre les deux premiers : 0,0195 < 0,02, donc l'aire sous la courbe départage : **η = 2,5·10⁻⁴,
cible tous les 1000 pas** est retenu (le même réglage gagne avec les deux critères). Avec 3 graines, ces écarts
restent dans le bruit (écart-type ≈ 0,03) : le pilote sert seulement à fixer un jeu commun raisonnable, pas à
conclure sur les hyperparamètres.

## 6. Évaluation et métriques
- Tous les 5 000 pas (et au pas 0) : politique gloutonne (ε = 0) évaluée **exactement** :
  f = O·Π ∈ F_S, V^α(f) = (I − αP(f))⁻¹R(f), J = μᵀV^α(f).
- **Métrique principale : S final** = moyenne de S = (J − J_aléatoire)/(J_oracle − J_aléatoire) sur les
  **5 dernières évaluations** (pas 130k à 150k). Choix fait après le smoke test (1 graine, 30k pas, avant toute
  campagne) : le S d'un seul point oscille fortement d'une évaluation à l'autre (ex. 0,415 au dernier point
  contre 0,534 en moyenne pour `double`), ce qui ajouterait du bruit sans rapport avec les configurations.
  La moyenne des k derniers points est la pratique recommandée par Machado et al. (2018).
- **Surestimation finale** (mesure de H1) : surestimation exacte E_{i∼d(f)}[E_{o∼O(·|i)} max_a Q(o,a) − V^α_i(f)],
  avec d(f)ᵀ = (1 − α)μᵀ(I − αP(f))⁻¹ (état terminal exclu, renormalisée), **moyennée sur les 5 dernières
  évaluations**, comme S final.
- Secondaires : aire sous la courbe de S (moyenne des points d'évaluation hors pas 0), retour Monte-Carlo
  actualisé (100 épisodes gloutons, environnement séparé, graines 10 000–10 099), taux d'épisodes avec la base
  compromise, nombre moyen d'hôtes isolés.

## 7. Analyse statistique
- Par configuration : moyenne et IC à 95 % par bootstrap percentile (10 000 rééchantillonnages des graines).
- Courbes d'apprentissage : moyenne sur les graines, bande d'IC à 95 % (bootstrap par point).
- Effets factoriels (codage −1/+1) : pour chaque graine, effet principal d'un facteur = moyenne des 4
  configurations avec − moyenne des 4 sans ; interactions de même. IC bootstrap sur les 10 graines ;
  p-valeur = test des rangs signés de Wilcoxon apparié, bilatéral, exact (n = 10) ; correction de Holm
  à l'intérieur de chaque famille de 7 effets (α = 0,05, familles définies au §1).
- H2 : pour chaque graine s, Δ_s = effet principal du PER à FPR 0,05 − effet principal du PER à FPR 0,30
  (mêmes graines 0–9 dans les deux campagnes) ; IC bootstrap et Wilcoxon sur les 10 valeurs Δ_s.
- **Règles de décision** : effet retenu si l'IC à 95 % exclut 0 **et** p (de Holm, sauf H2) < 0,05 ;
  « absence d'effet pratique » seulement si l'IC à 90 % est inclus dans [−SESOI ; +SESOI] (TOST), avec
  SESOI = 0,05 pour S et 1,76 pour la surestimation, soit 0,05 × (J_oracle − J_aléatoire) = 0,05 × 35,21 :
  la même échelle (5 % de l'écart oracle − aléatoire) dans les deux cas ; sinon « non concluant ».
- Comparaison aux références : S de chaque configuration vs S exact des heuristiques (valeurs exactes, sans IC).

## 8. Règles de fonctionnement
- Aucun run n'est écarté. Un run qui échoue (erreur logicielle) est relancé avec la même graine et noté.
- Aucun hyperparamètre n'est modifié après le tag `protocol-v1`.
- Tous les chiffres du rapport sont produits par des scripts lisant les CSV bruts de `results/raw/`.
- Les campagnes sont lancées depuis le commit du tag `protocol-v1`, avec les mêmes versions de Python, PyTorch et
  NumPy sur les deux machines : les deux campagnes tournent dans l'image Docker `dqn-cyber` construite au tag
  (Python 3.11, versions figées dans `requirements.txt` et le `Dockerfile`) ; chaque `<run>_config.json`
  enregistre le commit et ces versions. Un même run
  est reproductible sur une même machine ; entre deux processeurs différents, les résultats peuvent différer
  au niveau des arrondis, ce qui ne change pas le plan apparié (toutes les configurations d'une campagne
  tournent sur la même machine).
