# Phase 6 — Challenger LightGBM et recommandation

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Reproduction | `make challenger` (environ 40 min, 30 essais Optuna) |
| Sorties | [reports/challenger/](../reports/challenger/) : rapport, importance, essais Optuna, contraintes ; `artifacts/challenger.joblib` |

## 1. Conception

| Choix | Justification statistique | Justification métier / réglementaire |
|---|---|---|
| Mêmes 137 candidates et mêmes plis par personne que le champion | Comparaison appariée honnête : seule la méthode change | Mêmes exclusions éthiques et de politique |
| 37 contraintes monotones (sens métier de la Phase 4) | Régularise et empêche les inversions locales | Un retard plus long ne peut pas baisser la PD |
| Pas de rééquilibrage des classes | PD calibrée sur le vrai taux | Le cut-off se fixe sur une PD exacte |
| Optuna TPE, 30 essais, élagage médian (10 élagués) | Recherche efficace d'un espace à 7 dimensions | Budget compatible avec un poste de travail |
| Nombre d'arbres déduit de la CV (moyenne × 1,25 = 1 099) | Pas de fuite par early stopping sur la validation | La validation reste propre pour la calibration |
| `deterministic=True`, graines fixées | Résultat reproductible | Auditabilité |

Hyperparamètres retenus : 9 feuilles, au moins 1 925 observations par feuille, 34 % des variables par arbre, λ₂ = 0,31. Ce sont **des arbres très régularisés**, cohérents avec un signal diffus sur 137 variables. Meilleure AUC en CV : 0,7833.

## 2. Comparaison sur le bloc validation

| Modèle | Gini [IC 95 %] | KS | Brier | PSI score (nouvelle population) |
|---|---|---|---|---|
| **Challenger** | **0,570** [0,557 ; 0,583] | 0,432 | 0,0659 | 0,006 |
| Champion | 0,513 [0,499 ; 0,526] | 0,385 | 0,0681 | 0,004 |
| Challenger + `BUR_BB_*` | 0,571 | 0,435 | 0,0659 | 0,015 |

- **Écart challenger − champion** (bootstrap apparié, 500 tirages) : **+0,057 [+0,051 ; +0,064]**, toujours positif.
- **Variante `bureau_balance`** : +0,001 [−0,001 ; +0,003], non significatif, pour un PSI multiplié par 2,5. **La décision P3-3 est confirmée** : exclure ces variables ne coûte rien.

**Ce qui porte le gain** :
- `EXT_SOURCE_2` et `_3` font 29 % du gain des arbres ;
- `ORGANIZATION_TYPE` (58 modalités) en fait 6 % : la scorecard ne pouvait pas l'exploiter, faute de classes de 5 % ;
- les interactions font le reste.

## 3. Recommandation

Le critère n°2 du cadrage, « challenger retenu si ≥ +3 pts de Gini, gain de profit significatif et motifs stables », **est rempli**. Chiffres sur le test (Phases 7 à 9) :

| Critère | Mesure | Rempli |
|---|---|---|
| Gini | +5,95 pts, IC [+5,2 ; +6,7] | oui |
| Profit au scénario 80 % | 0,65 contre 0,56 G UM (+16 %) | oui |
| Stabilité des motifs | 1er motif identique pour 76 % des refusés | partiellement |

Le reste de la comparaison :

| Dimension | Champion (scorecard) | Challenger (LightGBM) |
|---|---|---|
| Explicabilité | Grille publiable, motifs exacts par points perdus, vérifiables à la main | SHAP exact mais à reconstruire à chaque décision ; 137 variables |
| Données à fournir en production | 18 attributs | 137 attributs, d'où un risque de training/serving skew plus élevé |
| Validation interne | Méthode standard, rapide | Revue SHAP, monotonie, stabilité des interactions |
| Maintenance | Recalibrage simple ; refonte lisible | Ré-optimisation ; dérives plus difficiles à attribuer |
| Équité | DI sexe 0,91, âge 0,70 | DI sexe 0,90, âge 0,72 |

**Recommandation : option A.**
- **Option A (recommandée)** : le **champion en production immédiatement**, et le **challenger en scoring parallèle (« shadow ») pendant 6 mois**. Il est calculé sur chaque demande, journalisé et suivi, mais ne décide pas. Sa promotion se fait à l'issue d'une revue de validation interne, sur la base du backtesting des premières cohortes et de la stabilité des motifs SHAP.
  - *Pourquoi* : le gain est réel, mais un modèle à 137 variables soumis à l'AI Act (système à haut risque) doit d'abord prouver en conditions réelles que ses motifs restent stables et que l'alimentation de ses variables est fiable.
  - *Coût d'opportunité* : environ 0,09 G UM pour 61 500 demandes, soit environ 1 460 UM par demande, pendant la période parallèle.
- **Option B** : promotion immédiate du challenger, si le comité juge que le gain de profit l'emporte sur le risque de modèle. Il faudrait alors industrialiser d'abord le calcul des 137 attributs et des motifs SHAP.

## 4. Limites

- **Le gain d'AUC repose en partie sur `ORGANIZATION_TYPE`**, une variable à forte cardinalité dont le pouvoir de proxy n'a pas été audité séparément.
- **30 essais Optuna** : l'AUC en CV plafonne vers 0,783 dès l'essai 6 (0,7827). Un budget plus large gagnerait probablement moins de 0,001.
- **Les motifs SHAP portent sur la log-cote du booster**, pas sur des points : ils ne sont pas directement comparables à la grille du champion.
