# Phase 3 — Stratégie de validation

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Statut | Livré, en attente de validation |
| Reproduction | `make split shift` |
| Sorties | `data/processed/splits.parquet` (non versionné), [reports/splits_summary.json](../reports/splits_summary.json), [reports/population_shift.json](../reports/population_shift.json) |

Décisions de la Phase 2 (P2-1 à P2-5) : validées le 2026-10-26.

## 1. Pourquoi un découpage aléatoire seul est insuffisant en risque de crédit

Un découpage aléatoire estime la performance **sur la même population, à la même époque**. Or un modèle d'octroi est appliqué à des demandes **futures**, et trois mécanismes rendent ces deux situations différentes :

| Mécanisme | Effet sur un découpage aléatoire | Exemple dans nos données |
|---|---|---|
| **Dérive temporelle** (cycle économique, changement de produit, de politique d'octroi ou de canal) | La performance mesurée est celle d'un monde figé, donc optimiste | `application_test` : conditions de crédit et collecte bureau différentes (§4) |
| **Dépendance entre observations** (même emprunteur, même ménage) | Le modèle « reconnaît » en test des personnes vues en apprentissage | 7 % des demandes appartiennent à des personnes multi-demandeuses (§3) |
| **Biais de sélection évolutif** | La population acceptée change avec la politique, donc la base d'apprentissage aussi | Limite R3 du cadrage |

**Argument réglementaire :**
- Les guidelines EBA sur l'estimation des PD (EBA/GL/2017/16) et l'article 185 du CRR exigent un backtesting, c'est-à-dire la confrontation des PD estimées aux défauts **observés ensuite**.
- L'EBA/GL/2020/06 demande un suivi de la performance des modèles d'octroi dans le temps.

Une validation purement aléatoire ne répond à aucune de ces exigences.

**Argument statistique :** la validation croisée aléatoire suppose des observations indépendantes et identiquement distribuées (i.i.d.). Les deux hypothèses sont violées ici : les observations ne sont pas indépendantes (doublons de personnes) et la population de déploiement n'a pas la même distribution (dérive).

## 2. Contrainte : un vrai échantillon out-of-time est impossible

Les données ne contiennent **aucune date calendaire** : toutes les variables `DAYS_*` sont relatives à la date de la demande.

J'ai testé une reconstruction : si `SK_ID_PREV` était attribué chronologiquement, l'identifiant d'une demande antérieure et sa date relative permettraient de dater chaque demande courante.

**Résultat négatif** : chez les 225 k clients ayant au moins 3 demandes antérieures, la corrélation de Spearman entre identifiant et date de décision est de **0,016** (médiane). Elle n'est forte (ρ > 0,9) que chez 4 % des clients, ce qui est compatible avec le hasard. Les identifiants sont anonymisés aléatoirement, et aucun ordre temporel n'est reconstructible.

**Conséquence** : l'out-of-time est **simulé** par trois dispositifs complémentaires (§4), chacun avec ses limites.

## 3. Découpage retenu

### 3.1 Groupes-personnes

Une même personne n'a pas d'identifiant, mais les **différences** entre dates relatives ne dépendent pas de la date de la demande. Pour une même personne, `DAYS_BIRTH − DAYS_ID_PUBLISH` et `DAYS_BIRTH − DAYS_REGISTRATION` sont constantes d'une demande à l'autre. Avec le sexe, elles forment une signature.

| Constat | Valeur |
|---|---|
| Demandes (train + test Kaggle) partageant une signature | 25 394 (7,1 %), en 12 315 groupes, au plus 10 demandes par groupe |
| P(défaut de la 2ᵉ demande \| 1ʳᵉ en défaut), paires du train | **34 %**, contre 8 % de base, ce qui confirme qu'il s'agit des mêmes personnes |
| Taux de défaut des multi-demandeurs | 5,9 %, contre 8,2 % pour les autres |

**Mesure du biais** : même modèle (gradient boosting par défaut), validation croisée à 5 plis sur le train complet.

| Validation croisée | AUC globale | AUC sur les multi-demandeurs |
|---|---|---|
| Aléatoire | 0,7833 | 0,7693 |
| **Par groupe-personne** | 0,7830 | **0,7606** |

Lecture honnête :
- le biais **global est négligeable** (0,0003), car seules 7 % des lignes sont concernées ;
- il est réel sur le segment concerné (−0,009 d'AUC) ;
- le découpage par groupe ne coûte rien et supprime une source d'optimisme, que l'auditeur aurait pu soulever. Il est donc retenu, même si l'enjeu chiffré est modeste.

### 3.2 Les trois blocs et leurs rôles

Découpage `StratifiedGroupKFold` en 5 blocs (graine 42) :
- stratification sur **défaut × type de contrat** ;
- groupes = personnes.

| Bloc | Part | Lignes | Taux de défaut | Part revolving | Usage | Interdit |
|---|---|---|---|---|---|---|
| **Train** | 60 % | 184 503 | 8,07 % | 9,52 % | Binning, WOE, sélection, ajustement, CV à 5 plis (hyperparamètres) | — |
| **Validation** | 20 % | 61 502 | 8,07 % | 9,52 % | Early stopping, calibration (Platt / isotonique), choix du cut-off, comparaison champion / challenger | Toute sélection de variable |
| **Test** | 20 % | 61 502 | 8,07 % | 9,52 % | **Une seule évaluation finale** (Phase 7), intervalles de confiance par bootstrap | Toute décision de modélisation |

**Pourquoi un bloc de validation distinct des plis de CV ?** La calibration et le cut-off s'ajustent sur des prédictions. Les ajuster sur les prédictions hors pli du train serait possible, mais ces prédictions viennent de 5 modèles différents, et non du modèle final. Un bloc dédié calibre **le modèle qui sera déployé**.

**Contrôles automatiques** ([reports/splits_summary.json](../reports/splits_summary.json)) :
- 0 groupe à cheval sur deux blocs ;
- 0 groupe à cheval sur deux plis de CV ;
- taux de défaut identiques à 0,0001 près ;
- empreinte du découpage stable d'une exécution à l'autre.

### 3.3 Validation croisée sans contamination

Tout ce qui apprend des données (binning optimal, WOE, imputation, sélection par IV, calibration) est un **composant de pipeline**, réajusté sur chaque pli d'apprentissage via `out_of_fold_predict`. Celui-ci instancie un `clone` neuf par pli.

Un test reproduit le piège classique (Ambroise et McLachlan, 2002) :
- données : 2 000 variables de bruit pur et une cible aléatoire ;
- en sélectionnant les 20 « meilleures » variables **avant** la CV, l'AUC dépasse 0,75 ;
- en sélectionnant **dans** chaque pli, elle revient à 0,5.

Ce test fait partie de la CI.

## 4. Simulation de l'out-of-time

### 4.1 `application_test` : une population nouvelle

La validation adversariale (classifieur entraîné à distinguer le train de `application_test`) révèle une **rupture forte** :

| Variante | AUC adversariale | Taille effective après repondération |
|---|---|---|
| Toutes variables | **0,962** | 32 146 (10,5 % du train) |
| Sans les variables `bureau_balance` | **0,948** | 42 495 (13,8 %) |

Une AUC de 0,5 signifierait deux populations indiscernables. Les principaux écarts :

| Écart | Train | `application_test` | Interprétation |
|---|---|---|---|
| Couverture `bureau_balance` | 29 % | **87 %** | Changement de collecte : historique bureau mensuel récupéré quasi systématiquement |
| Annuité / crédit (médiane) | 0,050 | 0,061 (+23 %) | Crédits plus courts : changement de gamme ou de tarification |
| Part de revolving | 9,5 % | 0,9 % | Changement de mix produit |
| Demandes au bureau sur un an (médiane) | 1 | 2 | Plus de consultations |

Ce profil correspond à **une autre période ou à un autre processus**, et non à un échantillon aléatoire mis de côté. C'est la meilleure image disponible de la population de déploiement. Elle n'a pas de cible : elle sert à mesurer la **dérive**, pas la performance.

Une première version du calcul donnait une AUC de 1,0. C'était un artefact : les variables texte étaient encodées séparément pour chaque population. La fonction `to_numeric_matrix` impose désormais un encodage commun, avec une docstring qui documente le piège.

### 4.2 Les trois dispositifs

| Dispositif | Ce qu'il mesure | Ce qu'il ne mesure pas | Phase |
|---|---|---|---|
| **A. PSI et dérive sur `application_test`** | Stabilité des variables et du score sur une population réellement différente | La performance (pas de cible) | 7, 11 |
| **B. Évaluation repondérée** : test pondéré par w = p / (1 − p) (validation adversariale) pour qu'il ressemble à `application_test` | La performance attendue sur la nouvelle population, **à relation variable-défaut inchangée** | Un changement de cette relation (*concept drift*) : seul un vrai backtesting le peut | 7 |
| **C. Stress tests par segment** : performance sur les sous-populations qui changent (thin file, retraités, revolving, déciles d'annuité / crédit) | La robustesse aux variations de mix | Les segments jamais observés | 7 |

**Fiabilité du dispositif B** : la taille effective n'est que de 10 % environ.
- Sur le bloc test (61,5 k lignes), cela représente environ 6 400 observations effectives, dont environ 500 défauts.
- C'est suffisant pour une AUC avec un intervalle de confiance (largeur d'environ ±0,02), insuffisant pour une calibration fine par grade.
- Les résultats B seront donc toujours présentés **avec leur intervalle bootstrap et leur taille effective**.

## 5. Conséquences pour les phases suivantes

| # | Constat | Conséquence proposée |
|---|---|---|
| C1 | `BUR_BB_*` manquants à 70 % en train contre 13 % en déploiement | **Le manquant de ces variables reflète la collecte, pas le client.** Une scorecard qui apprend un WOE « manquant » sur une population à 70 % de manquants l'appliquerait mal à une population à 13 %. Proposition : **exclure `BUR_BB_*` du champion**, et les tester dans le challenger avec un suivi PSI dédié. |
| C2 | Annuité / crédit décalé de +23 % | Variable à forte dérive attendue : à conserver seulement si son PSI sur `application_test` reste < 0,25 après binning (Phase 4) |
| C3 | Revolving quasi absent en déploiement | D3 (modèle unique + variable produit) reste valable, mais le cut-off revolving sera calibré sur peu de cas : à signaler |
| C4 | Bloc test touché une seule fois | Toute réévaluation après une modification du modèle doit être tracée dans MLflow (tag `test_evaluation`) |

## 6. Limites

- **La signature personne est approchée.** Une personne qui change de pièce d'identité entre deux demandes n'est pas reconnue, d'où un biais résiduel faible. Une coïncidence entre deux personnes distinctes se contente de les garder ensemble, sans conséquence.
- **L'évaluation repondérée suppose une relation variable-défaut inchangée.** Elle ne détecte pas un changement de comportement des emprunteurs, par exemple en période de crise.
- **Aucun dispositif ne remplace un backtesting sur des défauts réellement observés.** Le plan de monitoring (Phase 11) devra le prévoir dès les premiers défauts à 12 mois.
- **Le découpage 60/20/20 réduit l'échantillon d'apprentissage.** Avec 15 k défauts en train, il reste largement suffisant pour une scorecard de 15 à 25 variables.
