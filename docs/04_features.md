# Phase 4 — Binning, WOE/IV et sélection des variables

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Statut | Livré ; décisions de la Phase 3 (P3-1 à P3-4) appliquées |
| Reproduction | `uv run scoring select` puis `uv run scoring select --without-ext-source` (environ 5 min chacune) |
| Configuration | [configs/binning.yaml](../configs/binning.yaml) |
| Sorties | [reports/selection/](../reports/selection/), [reports/selection_no_ext/](../reports/selection_no_ext/), runs MLflow `feature-selection*` |

Tout est appris sur le **seul bloc train** (184 503 demandes). Ni la validation ni le test n'interviennent.

## 1. Binning optimal supervisé

`optbinning` (programmation par contraintes, solveur CP) découpe chaque variable en classes.

| Contrainte | Valeur | Justification statistique | Justification métier / réglementaire |
|---|---|---|---|
| Monotonie du taux de défaut | Imposée, avec un **sens métier** pour 37 variables, sinon croissante ou décroissante au choix du solveur | Supprime les inversions dues au bruit d'échantillonnage | Un retard plus long ne peut pas rapporter plus de points ; une grille non monotone est indéfendable devant un client ou un validateur |
| Taille minimale de classe | 5 % | WOE estimée sur au moins 9 000 demandes, donc stable | Des points attribués sur quelques dizaines de cas seraient arbitraires |
| Nombre maximal de classes | 8 | Limite le surajustement | Grille lisible par un analyste |
| Manquants | Classe à part | Le manquant est informatif (Phase 2 : sans historique bureau, 10,1 % de défaut contre 7,7 %) | Aucune imputation, donc aucune valeur inventée |
| Modalités rares (< 1 %) | Regroupement métier explicite | Voir §1.1 | Règle auditable, identique en production |

### 1.1 Défaut trouvé et corrigé : les modalités catégorielles

La première exécution produisait des classes catégorielles **sous la taille minimale**. `optbinning` n'applique pas la contrainte de 5 % aux modalités catégorielles.

| Variable | Classe | Part | WOE |
|---|---|---|---|
| `NAME_EDUCATION_TYPE` | « Academic degree » | 0,05 % (164 cas) | 2,09 |
| `NAME_INCOME_TYPE` | Chômeurs, étudiants, entrepreneurs, congé maternité | 0,02 % (55 cas) | −1,22 |

Deux corrections :
1. **Regroupements métier versionnés** (`category_merges`), vers la modalité voisine par nature *et* par taux de défaut observé. Exemples : « Academic degree » → « Higher education », « IT staff » → « Core staff ».
2. **Garde-fou générique** : toute variable dont une classe ordinaire reste sous 5 % est écartée (motif `bin_below_min_size`). `NAME_HOUSING_TYPE` et `NAME_TYPE_SUITE` sont écartées à ce titre.

Résultat : les mêmes 18 variables et la même AUC (0,7570 contre 0,7571). Les micro-classes n'apportaient aucun pouvoir prédictif robuste, seulement des points arbitraires.

**Limite** : regrouper les 22 chômeurs avec les salariés sous-estime probablement leur risque (36 % de défaut observé, sur trop peu de cas pour l'estimer). Il faut les traiter par une **règle de politique d'octroi**, pas par le modèle.

## 2. Entonnoir de sélection

Une ligne par colonne avec son motif : [reports/selection/variables.csv](../reports/selection/variables.csv).

| Étape | Restantes | Principaux motifs d'exclusion |
|---|---|---|
| Colonnes de la table de modélisation | 183 | — |
| Exclusions a priori (décisions validées) | 137 | familles redondantes `_MODE` / `_MEDI` (33), entourage social P2-3 (4), `bureau_balance` P3-3 (3), doublons P2-5 (2), métadonnées de dépôt (2), sexe D7 (1), taux d'effort P2-4 (1) |
| Filtres univariés | 60 | IV < 0,02 (76), classe < 5 % (2), IV instable entre plis (1 : `POS_N_LOANS`, coefficient de variation 0,68) |
| Redondance (corrélation des WOE > 0,70) | 44 | 16 variables, chacune rattachée à la variable plus informative qui la rend redondante |
| Sélection pas à pas en CV | **18** | 26 variables sans gain d'AUC suffisant (< 0,0005), ou qui inversaient un signe, ou dégradaient le VIF |

**Aucune variable n'a été écartée pour suspicion de fuite (IV ≥ 0,5), ni pour dérive sur la nouvelle population (PSI > 0,25).**

### 2.1 Méthode multivariée

- **Pas à pas ascendant en CV à 5 plis par groupe-personne**, sur des WOE **réapprises dans chaque pli** (règle anti-contamination de la Phase 3).
- **Critère d'entrée** : gain d'AUC moyen hors pli ≥ 0,0005, signe du coefficient identique au signe univarié **dans les 5 plis**, et VIF ≤ 5.
- **Pourquoi pas les p-values ?** Avec 184 k observations, presque tout est « significatif » : la p-value ne discrimine plus. Le gain hors pli mesure l'apport réel à la décision.

### 2.2 Les 18 variables retenues

| Rang | Variable | Famille | IV | PSI nouvelle pop. | AUC CV cumulée |
|---|---|---|---|---|---|
| 1 | `EXT_SOURCE_3` | Score externe | 0,341 | 0,007 | 0,658 |
| 2 | `EXT_SOURCE_2` | Score externe | 0,312 | 0,008 | 0,709 |
| 3 | `EXT_SOURCE_1` | Score externe | 0,149 | 0,064 | 0,720 |
| 4 | `INST_DPD_MAX_12M` | Comportement de paiement | 0,084 | 0,003 | 0,729 |
| 5 | `APP_GOODS_CREDIT` | Demande | 0,075 | 0,031 | 0,735 |
| 6 | `OCCUPATION_TYPE` | Profil | — | 0,001 | 0,739 |
| 7 | `CC_UTIL_MEAN_12M` | Carte | — | 0,000 | 0,742 |
| 8 | `DAYS_EMPLOYED` | Profil | — | 0,005 | 0,744 |
| 9 | `PREV_REFUSED_SHARE` | Historique Home Credit | — | 0,010 | 0,747 |
| 10 | `BUR_DEBT_RATIO_ACTIVE` | Bureau | — | 0,006 | 0,748 |
| 11 | `INST_LATE_SHARE` | Comportement de paiement | — | 0,006 | 0,750 |
| 12 | `APP_ANNUITY_CREDIT` | Demande | — | 0,054 | 0,752 |
| 13 | `NAME_INCOME_TYPE` | Profil | — | 0,001 | 0,753 |
| 14 | `NAME_EDUCATION_TYPE` | Profil | 0,047 | 0,001 | 0,754 |
| 15 | `BUR_ACTIVE_SHARE` | Bureau | 0,093 | 0,003 | 0,755 |
| 16 | `PREV_ASKED_GRANTED_RATIO` | Historique Home Credit | 0,033 | 0,007 | 0,756 |
| 17 | `PREV_AMT_CREDIT_MEAN` | Historique Home Credit | 0,024 | 0,030 | 0,756 |
| 18 | `OWN_CAR_AGE` | Profil | 0,021 | 0,001 | **0,757** |

Pour les IV non reportées ici, voir [variables.csv](../reports/selection/variables.csv). VIF maximal : **1,34**, donc aucune colinéarité.

### 2.3 Revue métier des signes

**Sens monotones.** Tous les sens observés sont conformes au sens imposé ou plausibles. Deux cas méritent un commentaire :
- `PREV_ASKED_GRANTED_RATIO` décroissant : un ratio < 1 signifie que le crédit accordé dépassait le montant demandé, autrement dit **assurance ou frais financés**. C'est le même mécanisme que `APP_GOODS_CREDIT`, donc le sens est cohérent. La définition du dictionnaire était trompeuse et a été corrigée.
- `APP_ANNUITY_CREDIT` décroissant : une annuité élevée rapportée au crédit signifie un crédit court, moins exposé aux aléas de vie.

**Catégorielles.** Les classes sont ordonnées par risque par construction ; la cohérence se vérifie sur la table :
- éducation : diplôme supérieur 5,4 % de défaut, contre 8,9 % pour les autres niveaux, ce qui respecte l'ordre des diplômes ;
- revenu : retraités 5,4 %, fonctionnaires 5,9 %, indépendants 7,4 %, salariés 9,6 %.

**Sens non imposés.** Les 4 variables laissées au choix du solveur ont reçu un sens plausible, validé ici : `APP_ANNUITY_CREDIT`, `OWN_CAR_AGE` (voiture ancienne → plus risqué), `PREV_ASKED_GRANTED_RATIO` et `PREV_AMT_CREDIT_MEAN` (gros crédits passés accordés → client établi).

## 3. Dépendance aux scores externes (risque R5)

| Variante | Variables | AUC CV | Gini CV |
|---|---|---|---|
| Avec `EXT_SOURCE_1/2/3` | 18 | **0,757** | **0,514** |
| Sans (repli) | 20 (plafond atteint) | 0,720 | 0,440 |

Les 3 scores externes sont les 3 premières variables entrées. Les retirer coûte **7,4 points de Gini** et fait passer sous l'objectif de 0,50.

**Recommandation (appliquée par défaut) :**
- garder les `EXT_SOURCE` dans le champion ;
- conserver la variante sans eux comme **modèle de repli** documenté, en cas d'indisponibilité du fournisseur ou d'échec de la revue de provenance ;
- en conditions de production : contrat de données avec le fournisseur (méthode, date de calcul, absence de variables protégées), PSI dédié, et alerte si la part de manquants change.

## 4. Points de vigilance

- **L'âge n'est pas retenu.** Son information passe par `NAME_INCOME_TYPE` (retraités, corrélation des WOE 0,49), `DAYS_EMPLOYED` et `EXT_SOURCE_1`. Le modèle n'utilise pas l'âge directement, mais **reste exposé à ses proxys** : à quantifier en Phase 9.
- **`OCCUPATION_TYPE` est un proxy probable du sexe** (chauffeurs et ouvriers majoritairement masculins) : à auditer en Phase 9.
- **La sélection pas à pas est gloutonne.** Elle ne garantit pas le meilleur sous-ensemble, et les derniers gains (≈ 0,0006) sont à la limite du bruit. Les variables 16 à 18 sont candidates à la suppression si la parcimonie est privilégiée (−0,002 d'AUC).
