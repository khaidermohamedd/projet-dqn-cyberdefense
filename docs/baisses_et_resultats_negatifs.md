# Baisses, résultats négatifs et incidents

Ce document recense toutes les baisses de valeurs et tous les résultats qui ne vont pas dans le sens attendu,
avec leurs chiffres, leur source et leur explication. L'énoncé accepte un résultat négatif ou non concluant
s'il est honnêtement analysé ; c'est ce que nous faisons ici, et le rapport reprendra ces points tels quels.

Pour chaque point, on sépare ce qui est **établi** (vérifié par un calcul) de ce qui est une **hypothèse**
(plausible, non testée). Aucun de ces constats n'a conduit à modifier le protocole (tag `protocol-v1`).

Sources des chiffres (toutes reproductibles à partir des CSV bruts) :

```
python -m analysis.stats results/raw/main --h2 results/raw/variation --out results/analysis      # H1 à H4
python -m analysis.exploratoire results/raw/main results/raw/variation --out results/analysis/exploratoire.csv
```

Les chiffres de `analysis.exploratoire` sont **exploratoires** : hors protocole, sans correction de Holm,
p-valeurs indicatives.

---

## 1. Hypothèses pré-enregistrées non confirmées

| | Attendu | Obtenu | Décision (§7 du protocole) |
|---|---|---|---|
| H1 | Double réduit la surestimation | −1,37 ; IC95 [−1,95 ; −0,74] ; p = 0,0098 ; p Holm = 0,068 | non concluant |
| H2 | l'effet du PER diminue quand le FPR augmente | Δ = −0,000 ; IC95 [−0,013 ; +0,014] ; p = 0,92 | absence d'effet pratique |
| H3 | Dueling améliore S | +0,010 ; IC95 [+0,000 ; +0,022] ; p Holm = 0,74 | absence d'effet pratique |
| H4 | au moins une interaction d'ordre 2 | +0,001 à +0,003, toutes dans ±0,05 | absence d'effet pratique |

**H1, pourquoi « non concluant » malgré un IC qui exclut 0.** Établi : 8 graines sur 10 vont dans le sens
attendu (les deux autres : +0,44 et +0,03). Avec n = 10, le p exact de Wilcoxon ne descend jamais sous
2/2¹⁰ ≈ 0,002 ; la correction de Holm sur 7 effets multiplie le plus petit p par 7, donc il faut que 9 ou 10
graines aillent dans le même sens pour passer sous 0,05. Ici 0,0098 × 7 = 0,068. L'IC à 90 % [−1,87 ; −0,84]
dépasse le SESOI (1,76) : on ne peut pas non plus conclure à l'absence d'effet. C'est une limite de puissance du
plan (10 graines, 7 effets par famille), pas une erreur de calcul. Dans le rapport : la direction est celle
attendue, sans être démontrée.

**H2, pourquoi le PER n'apporte rien.** Établi : l'effet du PER vaut −0,005 à FPR 0,05 et −0,005 à FPR 0,30 ;
l'IC de Δ est étroit (±0,014), donc ce n'est pas un manque de puissance. Hypothèse de départ (note de cadrage) :
le PER rejoue en priorité les transitions à forte erreur, donc aussi le bruit des alertes. Cette hypothèse
prédisait un PER moins utile quand le bruit augmente ; les données ne le montrent pas. **Nous n'avons pas
d'explication établie** de l'absence d'effet du PER.

**H3, pourquoi Dueling n'aide pas.** Établi : +0,010, dans la zone négligeable. Hypothèse de départ : beaucoup
des 16 actions ont des valeurs proches, ce qui favorise Dueling. Non vérifiée ici ; nous n'avons pas mesuré
l'écart de valeur entre actions.

**H4.** Établi : les effets sont additifs dans la limite de ±0,05 ; aucune interaction n'est mesurable.

---

## 2. Baisses de S

### 2.1 S baisse quand le bruit des alertes augmente

| FPR | S final moyen (8 configs) | Plafond sans mémoire (borne inférieure) | Écart |
|---|---|---|---|
| 0,05 | 0,793 | ≥ 0,843 | ≥ 0,05 |
| 0,15 | 0,571 | ≥ 0,721 | ≥ 0,15 |
| 0,30 | 0,426 | ≥ 0,626 | ≥ 0,20 |

**Établi** : c'est attendu. L'agent ne voit que les alertes ; plus il y a de fausses alertes, plus des états
différents donnent la même observation, et la meilleure politique sans mémoire baisse elle aussi (calcul exact,
état d'avancement n°3, §5). Reproductible depuis le dépôt :
`python -m exact.memoryless --out results/analysis/plafond_sans_memoire.csv` (montée par coordonnées avec
l'évaluation exacte V^α(f) = (I − αP(f))⁻¹R(f), f = O·Π ; tests dans `tests/test_memoryless.py`). Les politiques
trouvées sont versionnées (`results/analysis/plafond_pi_fpr*.npy`) et redonnent ces S avec l'évaluateur des agents.
Ce sont des optimums locaux : des bornes inférieures du meilleur S sans mémoire, pas sa valeur exacte.

**Point ouvert** : l'écart entre nos agents et ce plafond grandit avec le bruit. Hypothèse : avec des états
confondus par l'observation, le Q-learning ne converge pas forcément vers la meilleure politique sans mémoire
(Singh, S. P., Jaakkola, T., Jordan, M. I., *Learning Without State-Estimation in Partially Observable Markovian
Decision Processes*, ICML 1994, p. 284–292, doi:10.1016/B978-1-55860-335-6.50042-8). Non testé ici.

### 2.2 Le S final est plus bas que le meilleur S atteint pendant l'entraînement

| FPR | pic − S final | tendance fin (130–150k moins 100–125k) | écart-type de S entre 100k et 150k | max − moyenne entre 100k et 150k |
|---|---|---|---|---|
| 0,05 | 0,033 | −0,000 ; IC95 [−0,005 ; +0,005] ; p = 0,99 | 0,026 | 0,023 |
| 0,15 | 0,087 | +0,003 ; IC95 [−0,006 ; +0,012] ; p = 0,65 | 0,057 | 0,073 |
| 0,30 | 0,097 | +0,013 ; IC95 [+0,003 ; +0,023] ; p = 0,018 | 0,068 | 0,093 |

**Établi : ce n'est pas une dégradation.** Si l'agent désapprenait en fin d'entraînement, la tendance serait
négative ; elle est nulle (FPR 0,05 et 0,15) ou positive (FPR 0,30). En revanche S oscille d'une évaluation à
l'autre (écart-type 0,03 à 0,07), et le maximum d'une courbe qui oscille est mécaniquement au-dessus de son
niveau (max − moyenne ≈ la « baisse »). La baisse vient donc de la lecture du pic, pas de l'agent.

C'est pour cette raison, observée dès les essais rapides (`docs/sanity_checks.md`), que le protocole a fixé
**avant les campagnes** la métrique principale comme la moyenne des 5 dernières évaluations et non le dernier
point ou le meilleur point.

Hypothèse sur l'origine de l'oscillation : la politique gloutonne change d'action quand deux valeurs Q sont
proches, et l'oscillation augmente avec le bruit (0,026 → 0,057 → 0,068). Non testée.

### 2.3 Creux en début d'entraînement à FPR 0,15

**Établi** : la courbe moyenne passe de 0,54 (10k pas) à 0,50 (20k pas), soit −0,046, puis remonte à 0,55 vers
40k et 0,57 vers 50k. À FPR 0,05 et 0,30, le plus fort creux de la courbe moyenne avant 60k est de 0,012 et
0,013, du même ordre que l'oscillation : pas de creux net.

Hypothèse : le creux tombe pendant la décroissance de ε (1,0 → 0,05 sur les 50k premiers pas) et pendant que la
surestimation est encore élevée (16,4 à 15k, 7,0 à 60k, moyenne des 8 configs). Non testée ; le creux est
résorbé bien avant la fenêtre de mesure (130k–150k) et n'affecte pas le S final.

### 2.4 À FPR 0,30, S monte encore à la fin

**Établi (exploratoire)** : +0,013 entre 100–125k et 130–150k, IC95 [+0,003 ; +0,023]. Le budget de 150 000 pas,
fixé par le protocole et identique pour toutes les configurations, ne suffit pas tout à fait à atteindre le
palier au bruit le plus fort. Le S final à FPR 0,30 est donc légèrement sous-estimé. À mentionner dans les
limites ; ce n'est pas une raison de changer le budget après coup.

### 2.5 Les agents ne battent pas toujours la meilleure heuristique

| FPR | S final moyen | Meilleure heuristique (valeur exacte) | Runs sous l'heuristique |
|---|---|---|---|
| 0,05 | 0,793 | 0,792 (patch aléatoire + restaurer) | 28 / 80 |
| 0,15 | 0,571 | 0,556 | 21 / 80 |
| 0,30 | 0,426 | 0,247 | 0 / 80 |

**Établi** : à faible bruit, DQN fait jeu égal avec une règle simple ; son avantage n'apparaît qu'avec du bruit.
La comparaison n'était pas un test pré-enregistré : elle est descriptive. À FPR 0,15, seule
`double+dueling+per` a tout son IC au-dessus de l'heuristique (0,586, IC95 [0,572 ; 0,600]).
Hypothèse : à faible bruit les alertes disent presque l'état, une règle simple est déjà bonne ; mais le
plafond (0,843) montre qu'on peut faire mieux, et nos agents ne le trouvent pas (lié au point 2.1).

### 2.6 PER seul est la configuration la plus basse à FPR 0,05 et 0,30

**Établi (descriptif)** : `per` vaut 0,779 contre 0,793 pour `base` à FPR 0,05, et 0,404 contre 0,426 à FPR
0,30 ; pas à FPR 0,15 (0,566 contre 0,562). Ces écarts (0,014 et 0,022) sont sous le SESOI et ne sont pas des
tests pré-enregistrés (seuls les 7 effets factoriels le sont). Ils ne doivent pas être présentés comme un effet
du PER : l'effet factoriel du PER, lui, vaut −0,005.

### 2.7 Variabilité entre graines

À FPR 0,15, la pire graine descend à 0,496 (`double+per`), sous la meilleure heuristique. C'est pour cela que le
protocole impose 10 graines appariées et des IC : une seule graine pourrait faire conclure n'importe quoi.

---

## 3. Incidents de déroulement (aucune perte de données)

| Incident | Conséquence | Vérification |
|---|---|---|
| Campagne de variation interrompue à 64/160 (Docker Desktop quitté) | 14 runs refaits depuis le début, même graine, même image, même tag | le journal s'ouvre en écriture (`"w"`) : un run refait écrase l'essai interrompu ; 160 runs complets, pas de doublon (revue de la PR #4) |
| Python 3.11.16 (campagne principale) contre 3.11.18 (variation) | image de base `python:3.11-slim` non figée | aucun test ne compare des runs des deux machines (H1, H3, H4 : principale ; H2 : variation) |
| `git_commit` = « inconnu » dans les `_config.json` | l'image ne contient pas git | commit du tag noté dans chaque `RUN_INFO.md` |
| Contrôle CartPole : graines 1 et 2 à 135,6 et 128,4 (critère 195) ; graine 0 à 391,0 | l'agent apprend (aléatoire ≈ 22) mais la politique finale varie selon la graine | `docs/sanity_checks.md` |
| Premier essai CartPole avec les réglages de CleanRL : 9,4 | trop peu de mises à jour en 200 000 pas | réglages d'origine retenus, documenté |
| Pilote : écart de 0,0195 entre les deux meilleurs η, sous le seuil de 0,02 | départage par l'aire sous la courbe, règle fixée avant le pilote | `PROTOCOL.md` §5 |
| Erreur dans `write_csv` (29/11) : la ligne H2 a deux colonnes de plus, le fichier `effects.csv` n'était pas écrit | corrigé, avec un test | les chiffres affichés étaient justes ; aucun résultat ne change |
