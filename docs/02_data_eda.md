# Phase 2 — Data engineering, qualité des données et EDA

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Statut | Livré, en attente de validation |
| Reproduction | `make data-quality features eda` (environ 1 min) |
| Sorties | `data/processed/features_{train,test}.parquet` (non versionnées), `reports/` (versionné) |

## 1. Table de modélisation

| Échantillon | Lignes | Colonnes | Remarque |
|---|---|---|---|
| `features_train` | 307 507 | 185 | 4 `CODE_GENDER = XNA` exclues (D4) |
| `features_test` | 48 744 | 184 | Sans cible : réservé au PSI et à la simulation de monitoring |

Les 185 colonnes se décomposent ainsi :
- les 122 colonnes d'origine ;
- 1 indicateur (`DAYS_EMPLOYED_ANOM`) ;
- 7 ratios métier sur la demande ;
- 55 agrégats issus des tables secondaires.

Chaque variable construite est définie dans [reports/feature_dictionary.csv](../reports/feature_dictionary.csv).

**Choix : environ 60 agrégats interprétables plutôt que des centaines d'agrégats mécaniques.**
- *Statistique :* les solutions Kaggle à plus de 1 000 variables gagnent environ 0,01 d'AUC au prix d'une forte redondance et d'un risque de surapprentissage.
- *Métier et réglementaire :* chaque variable de la scorecard doit pouvoir être expliquée par un analyste crédit et produire un motif de refus intelligible (RGPD art. 22, EBA/GL/2020/06). Le challenger pourra en ajouter en Phase 6 si le gain le justifie.

Les agrégats se répartissent en familles :

| Famille | Exemples | Fenêtres |
|---|---|---|
| Bureau de crédit | nombre de crédits actifs, encours / montant initial, pire statut de retard, crédits ouverts sur 12 mois | complet, 12 mois |
| Demandes antérieures | taux de refus, refus sur 12 mois, montant demandé / accordé | complet, 12 mois |
| Échéances | part payée en retard, retard maximal, part sous-payée, **tendance** (12 mois − historique) | complet, 12 mois |
| POS / cash | part des mois en retard, crédits encore actifs, échéances restant dues | complet, 12 mois |
| Carte | taux d'utilisation, **tendance** d'utilisation, retraits d'espèces, paiement / minimum exigé | complet, 12 mois |
| Demande | taux d'effort (annuité / revenu), crédit / revenu, prix du bien / crédit, âge | — |

Traitement des absences d'historique :
- un client absent d'une table a **0** pour les comptages (« aucun crédit ») ;
- il a un **manquant** pour les ratios (« ratio sans objet »).

Les deux situations ne portent pas la même information, et le manquant formera une classe à part en Phase 4.

## 2. Contrôles qualité

Le rapport complet est dans [reports/quality_report.json](../reports/quality_report.json).

### 2.1 Anomalies et traitements

| # | Constat | Volume | Traitement | Justification |
|---|---|---|---|---|
| Q1 | `DAYS_EMPLOYED = 365243` | 55 374 (18 %) | → manquant + indicateur `DAYS_EMPLOYED_ANOM` | Population à part (retraités et sans emploi), taux de défaut **5,4 % contre 8,7 %** : l'indicateur garde l'information. |
| Q2 | `ORGANIZATION_TYPE = 'XNA'` | 55 374 | → manquant | Correspond **exactement** aux lignes de Q1 : même population, information redondante. |
| Q3 | Sentinelles 365243 dans 5 colonnes de `previous_application` | 41 k à 934 k par colonne | → manquant | Signifie « sans objet » (ex. pas de tirage), et non une date future. |
| Q4 | `CODE_GENDER = 'XNA'` | 4 | Lignes exclues | Décision D4. |
| Q5 | `NAME_FAMILY_STATUS = 'Unknown'` | 2 | → manquant | Modalité de manquant déguisée. |
| Q6 | `bureau_balance` sans crédit parent dans `bureau` | 3,1 M lignes (11,4 %) | Écartées par jointure | Impossible à rattacher à un client. |
| Q7 | Paiements fractionnés dans `installments_payments` | 653 k doublons sur la clé échéance | Regroupés par échéance (somme payée, date du dernier versement) | Sinon une échéance réglée en 2 fois compterait double. |
| Q8 | `SK_ID_PREV` absents de `previous_application` | 9 % (échéances), 3 % (POS), 28 % (cartes) | **Conservés** | Le lien client (`SK_ID_CURR`) est valide ; seul le détail de la demande manque. |
| Q9 | Montants en devises différentes au bureau | < 0,1 % | Montants agrégés en `currency 1` uniquement | Sommer des devises différentes n'a pas de sens. |
| Q10 | `AMT_INCOME_TOTAL` max = 117 M (p99,9 = 900 k) | 1 valeur extrême | **Aucun traitement ici** | Le binning (Phase 4) neutralise l'effet ; plafonner ici serait un choix de modélisation déguisé en nettoyage. |

**Contrôles sans anomalie :** intégrité `SK_ID_CURR` à 100 % dans toutes les tables, aucun doublon de demande (hors identifiant), aucun montant négatif, âges entre 20,5 et 69 ans, aucune annuité supérieure au crédit.

### 2.2 Couverture des tables secondaires

| Table | Clients du train couverts | Taux de défaut sans historique |
|---|---|---|
| `bureau` | 85,7 % | **10,1 %** (contre 7,7 % avec historique) |
| `previous_application` | 94,6 % | 6,0 % |
| `credit_card_balance` | 28,3 % | — |

Le profil sans historique bureau (« thin file », 14 % des demandes) est **plus risqué que la moyenne**. Le manquant est donc informatif : c'est la justification statistique du traitement en classe à part (Phase 4).

## 3. Détection des fuites de données

### 3.1 Fuite temporelle (règle point-in-time, cadrage §3)

| Table | Constat brut | Traitement |
|---|---|---|
| `bureau.DAYS_CREDIT_UPDATE` | **17 dates postérieures à T0** | → manquant |
| `bureau_balance` | **611 k lignes au mois 0** (mois de la demande) | Supprimées |
| `bureau.DAYS_CREDIT_ENDDATE` | 603 k valeurs > 0 | **Conservées** : date contractuelle prévue, connue à T0 |
| `previous_application.DAYS_LAST_DUE_1ST_VERSION` | 224 k valeurs > 0 (hors sentinelles) | **Conservées** : échéance finale prévue |
| Autres tables | 0 violation | — |

**Le mois 0 est retiré par prudence.** Un mois de balance agrège des événements de tout le mois, y compris ceux postérieurs au jour de la demande. Retirer ce mois coûte un mois d'historique. Le garder exposerait à une fuite indétectable, puisque le jour exact de T0 dans le mois est inconnu.

Ces règles sont déclarées en un seul endroit ([src/scoring/data/cleaning.py](../src/scoring/data/cleaning.py)) et testées. Le rapport qualité compte les violations **après** neutralisation des sentinelles : une première version les comptait à tort comme des dates futures.

### 3.2 Fuite par la cible (filtre statistique)

Toute variable dont l'AUC univariée atteint 0,70 est signalée. Le meilleur modèle Kaggle complet atteint environ 0,80 : une variable seule proche de ce niveau encoderait probablement une information postérieure à la décision.

**Résultat : aucune variable signalée.** Les plus discriminantes sont les scores externes :

| Variable | AUC | Manquants |
|---|---|---|
| `EXT_SOURCE_3` | 0,679 | 19,8 % |
| `EXT_SOURCE_1` | 0,666 | 56,4 % |
| `EXT_SOURCE_2` | 0,656 | 0,2 % |
| `CC_UTIL_MEAN_12M` | 0,639 | 76,8 % |
| `BUR_ACTIVE_SHARE` | 0,584 | 14,3 % |
| `APP_AGE_YEARS` | 0,583 | 0 % |
| `INST_DPD_MAX_12M` | 0,578 | 29,3 % |

### 3.3 Fuites non détectables statistiquement — points ouverts

| Variable | Risque | Position proposée |
|---|---|---|
| `EXT_SOURCE_1/2/3` | Date de calcul inconnue. Un score calculé après l'octroi serait une fuite, et rien dans les données ne permet de le vérifier. | Garder, mais **comparer systématiquement les modèles avec et sans** (risque R5) |
| `DEF_30/60_CNT_SOCIAL_CIRCLE` | Défauts observés dans l'entourage du client : date inconnue, et **juger un client sur les défauts de ses proches pose un problème éthique** | Exclusion proposée (Phase 9), AUC faible de toute façon (0,519) |
| `AMT_REQ_CREDIT_BUREAU_*` | Demandes de consultation du bureau : celle de la demande courante est-elle comptée ? | Garder ; documenter |

## 4. EDA — enseignements

### 4.1 Cible et déséquilibre

- 24 825 défauts sur 307 507 demandes (**8,07 %**), soit un ratio de 11,4 bons pour 1 mauvais.
- **Aucun rééchantillonnage (SMOTE, sous-échantillonnage) pour le modèle champion.**
  - *Statistique :* le rééchantillonnage déforme les probabilités, qu'il faudrait recalibrer ensuite.
  - *Métier :* la règle de décision (PD < 7,7 %, cadrage §6.3) exige des PD calibrées sur le vrai taux.
  - Avec 24 k défauts, la classe minoritaire est largement assez nombreuse. Une pondération des classes pourra être testée pour le challenger en Phase 6, avec recalibration.

### 4.2 Relations remarquables avec le défaut

| Variable | Relation | Commentaire |
|---|---|---|
| Âge | 12,3 % (≤ 25 ans) → 4,9 % (> 60 ans), **monotone décroissante** | Très discriminant, mais attribut protégé : arbitrage en Phase 9 (D7) |
| `EXT_SOURCE_3` (déciles) | 20 % → 3,2 %, monotone | Manquant à 9,3 %, au-dessus de la moyenne |
| Taux d'effort (quintiles) | 7,2 % → 8,5 % | **Faible et à peine monotone** (AUC 0,52) |
| Sexe | Hommes 10,1 % / femmes 7,0 % | Exclu du modèle (D7), mais des **proxys** existent (ex. `OCCUPATION_TYPE` : chauffeurs 11,3 %, comptables 4,8 %) : audit en Phase 9 |
| Type de revenu | Retraités 5,4 %, fonctionnaires 5,8 %, salariés 9,6 % | Modalités rares (chômeurs : 22 cas, 36 %) à regrouper |
| Éducation | Supérieur 5,4 % / secondaire inférieur 10,9 % | Monotone et cohérent |

**Le taux d'effort est peu discriminant, et c'est un point d'attention métier.** C'est pourtant le critère d'octroi central des régulateurs (solvabilité, CCD2 art. 18). Deux pistes :
- l'ancien processus filtrait probablement déjà les taux d'effort élevés, donc la variable est tronquée dans les données d'acceptés (biais de sélection R3) ;
- il manque les charges existantes du client.

Je recommande de le garder comme **règle de politique** (seuil d'exclusion) plutôt que de compter sur son poids statistique.

### 4.3 Redondances (pour la Phase 4)

| Paire | Spearman | Action proposée |
|---|---|---|
| `FLAG_EMP_PHONE` / `DAYS_EMPLOYED_ANOM` | 1,00 | Doublon exact : ne garder que l'indicateur |
| `DAYS_BIRTH` / `APP_AGE_YEARS` | 1,00 | Ne garder que l'âge en années (lisible) |
| `AMT_CREDIT` / `AMT_GOODS_PRICE` | 0,985 | Garder le ratio `APP_GOODS_CREDIT` et un seul montant |
| Familles `_AVG` / `_MODE` / `_MEDI` (logement) | > 0,95 | Une seule par famille ; ces 47 colonnes ont plus de 50 % de manquants |
| `PREV_N_REFUSED` / `PREV_REFUSED_SHARE` | 0,977 | Choix par IV |
| `BUR_BB_DPD_SHARE` / `BUR_BB_WORST_STATUS` | 0,97 | Choix par IV |

Au total, 65 paires ont |ρ| > 0,95. La sélection finale se fera par IV et VIF sur le seul échantillon d'apprentissage.

## 5. Reproductibilité

Un validateur doit pouvoir régénérer la table de modélisation **à l'identique, au bit près**. Trois sources d'instabilité ont été trouvées et corrigées :

1. **Ordre des lignes après jointure :** il n'est pas garanti. Il est corrigé par un tri final sur `SK_ID_CURR`. Sans ce tri, le découpage de la Phase 3 changerait d'une exécution à l'autre.
2. **Ordre de sommation dans les agrégations :** une somme de flottants dépend de l'ordre d'addition. Deux exécutions différaient d'environ 1e-12 sur 14 colonnes. L'ordre est maintenant imposé par un tri total, avec `maintain_order=True` (sans cette option, l'optimiseur supprime le tri).
3. **Découpage interne du fichier Parquet :** il dépendait du parallélisme. La taille des blocs est désormais fixe.

Une **empreinte de contenu** (`data/processed/features_manifest.json`) est calculée à chaque construction, et un test vérifie que deux constructions successives sont identiques.

## 6. Limites

- **L'EDA porte sur tout l'échantillon train.** Elle est purement descriptive : aucune décision de sélection n'est prise ici. IV, binning et sélection se feront en Phase 4 sur le seul échantillon d'apprentissage, faute de quoi le test serait contaminé.
- **Seuil anti-fuite (AUC ≥ 0,70) :** c'est un choix de jugement, pas une norme. Il ne détecte pas une fuite partielle (variable légèrement contaminée) ; d'où la revue qualitative du §3.3.
- **Retrait du mois 0 :** il retire de l'information potentiellement légitime. Son impact sera mesuré en Phase 6 (gain d'AUC avec et sans).
- **Empreinte de contenu :** elle est stable pour une version donnée de polars, dont la version est enregistrée. Un changement de version peut la modifier sans que les données aient changé.
