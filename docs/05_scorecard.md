# Phase 5 — Scorecard logistique champion

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Statut | Livré |
| Reproduction | `uv run scoring scorecard` (et `--selection selection_no_ext` pour le repli) |
| Configuration | [configs/scorecard.yaml](../configs/scorecard.yaml) |
| Sorties | [reports/scorecard/](../reports/scorecard/) : grille complète, coefficients, rapport ; `artifacts/scorecard.joblib` ; run MLflow `scorecard-selection` |

## 1. Modèle

Régression logistique **non pénalisée** sur les WOE des 18 variables, ajustée sur le bloc train (statsmodels) :

logit(PD) = α + Σ β_j · WOE_j

**Convention** : WOE = ln(% bons / % mauvais), donc tous les β doivent être négatifs.

**Contrôles :**
- 18 coefficients sur 18 sont négatifs ;
- toutes les p-values sont < 10⁻⁶ ;
- les intervalles de confiance à 95 % sont dans [coefficients.csv](../reports/scorecard/coefficients.csv).

Les coefficients sont compris entre −0,31 et −0,76 : proches de −1, ce qui est attendu sur des WOE faiblement corrélées (VIF ≤ 1,34). Aucune variable ne « surcompense » une autre.

## 2. Grille de points

| Paramètre | Valeur | Signification |
|---|---|---|
| Score de base | 600 | correspond à une cote bons / mauvais de 50 : 1 |
| PDO | 20 | +20 points = cote doublée |
| factor | 28,85 | = PDO / ln 2 |
| offset | 487,1 | = 600 − factor · ln 50 |

Chaque attribut reçoit un nombre **entier** de points :

points = round(−factor · (β · WOE + α/k) + offset/k)

Le score affiché est la somme des points. Il va de 444 à 677 sur le train. Grille complète : [scorecard_table.csv](../reports/scorecard/scorecard_table.csv).

| Variable | Amplitude (points) | | Variable | Amplitude (points) |
|---|---|---|---|---|
| `EXT_SOURCE_2` | 7 → 53 (46) | | `APP_GOODS_CREDIT` | 23 → 35 (12) |
| `EXT_SOURCE_3` | 8 → 50 (42) | | `APP_ANNUITY_CREDIT` | 30 → 42 (12) |
| `EXT_SOURCE_1` | 20 → 47 (27) | | `BUR_DEBT_RATIO_ACTIVE` | 24 → 36 (12) |
| `CC_UTIL_MEAN_12M` | 20 → 35 (15) | | `OCCUPATION_TYPE` | 26 → 36 (10) |
| `PREV_AMT_CREDIT_MEAN` | 23 → 38 (15) | | `PREV_ASKED_GRANTED_RATIO` | 27 → 37 (10) |
| `DAYS_EMPLOYED` | 26 → 40 (14) | | `OWN_CAR_AGE` | 29 → 37 (8) |
| `PREV_REFUSED_SHARE` | 22 → 36 (14) | | `NAME_INCOME_TYPE` | 29 → 37 (8) |
| `INST_DPD_MAX_12M` | 21 → 34 (13) | | `BUR_ACTIVE_SHARE` | 28 → 35 (7) |
| `INST_LATE_SHARE` | 23 → 36 (13) | | `NAME_EDUCATION_TYPE` | 30 → 36 (6) |

Exemple de lecture pour `INST_DPD_MAX_12M` (retard maximal sur une échéance au cours des 12 derniers mois) :

| Retard | Points |
|---|---|
| Aucun | 34 |
| 1 à 2 jours | 29 |
| 3 à 6 jours | 26 |
| 7 jours et plus | 21 |
| Pas d'échéance sur la période | 31 |

La grille est **lisible et monotone** pour un analyste.

## 3. Calibration

La PD est calibrée **sur le score affiché**, et non sur le logit brut. Deux clients de même score ont la même PD, et la PD baisse strictement quand le score monte. La grille publiée suffit donc à reproduire la décision.

| Méthode | Log-loss (CV 5 plis dans le bloc validation) |
|---|---|
| **Platt** (retenue) | **0,24708** |
| Isotone | 0,24741 |

Les deux méthodes sont comparées en validation croisée **à l'intérieur** du bloc validation : une isotone évaluée sur ses propres données d'ajustement serait mécaniquement avantagée. Platt l'emporte : la relation score / log-cote est déjà linéaire, comme attendu d'une logistique sur WOE.

**Contrôle de cohérence** : la pente de Platt donne un **PDO effectif de 20,2**, contre 20 visé. La mise à l'échelle est donc fidèle au risque réel : 20 points doublent bien la cote observée.

### 3.1 Tendance centrale

| | Valeur |
|---|---|
| Hypothèse de taux de long terme | 8,57 % (observé 8,07 % + 0,5 pt de prudence ; non estimable sur une seule période) |
| Décalage des log-cotes | +0,071 |
| PD moyenne, avant → après | 8,07 % → 8,57 % |

Le décalage préserve l'ordre des clients, donc la discrimination.

**Usage** : la **décision d'octroi utilise la PD calibrée point-in-time**, conformément au cadrage (§1, D1). La PD alignée est un exercice méthodologique, utile pour un usage de type IRB. L'appliquer au cut-off le rendrait plus restrictif sans fondement observé.

## 4. Performance (bloc validation, 61 502 demandes)

| Modèle | Gini | KS | Brier | Brier Skill | PD moyenne / taux observé |
|---|---|---|---|---|---|
| **Scorecard champion** | **0,513** | **0,385** | 0,0681 | 0,082 | 1,000 |
| Scorecard de repli (sans `EXT_SOURCE`) | 0,438 | 0,321 | 0,0700 | 0,057 | 1,000 |
| Legacy simulé (5 variables brutes, D6) | 0,238 | 0,184 | 0,0733 | 0,013 | 1,001 |

- **Surapprentissage négligeable** : Gini train 0,520 contre validation 0,513 (−0,007).
- **Gain sur le legacy : +27,5 points de Gini.** Le critère de succès « champion ≥ 0,50 » est atteint, à confirmer sur le test avec intervalle de confiance (Phase 7).
- **Le Brier Skill Score paraît modeste (8 %).** C'est normal pour un événement rare à 8 % : il mesure l'apport par rapport à une PD constante, et la discrimination fine se lit plutôt dans le Gini.

## 5. Limites

- **Arrondi des points** : il fait perdre une information négligeable (Gini 0,5127 avant arrondi, contre 0,5129 après calibration sur le score arrondi).
- **Dépendance aux scores externes** : environ la moitié de l'amplitude totale du score (115 points sur environ 230). Le modèle de repli existe, mais il est nettement moins bon.
- **Tendance centrale non estimée** : c'est une hypothèse, à remplacer par une moyenne de long terme dès que l'historique de la banque le permettra.
