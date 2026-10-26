# Phase 11 — Monitoring et gouvernance

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Reproduction | `make monitor` → [reports/monitoring/monitoring_report.json](../reports/monitoring/monitoring_report.json) |
| Seuils | [configs/monitoring.yaml](../configs/monitoring.yaml) |
| Code | [src/scoring/monitoring.py](../src/scoring/monitoring.py) |

## 1. Deux horloges

| Horloge | Fréquence | Données requises | Ce qu'elle détecte | Limite |
|---|---|---|---|---|
| **Dérive** | mensuelle, dès le 1er mois | les demandes du mois (sans cible) | changement de population, de collecte, de mix produit, de distribution du score | ne dit pas si le modèle se trompe |
| **Backtesting** | trimestrielle, dès que la 1ʳᵉ cohorte a 12 mois de recul | demandes accordées + défauts observés | perte de discrimination, PD sur- ou sous-estimées, classes mal calibrées | arrive au moins 12 mois après la décision ; ne voit que les acceptés |

La dérive est l'**alerte précoce**, le backtesting le **verdict**. Une dérive forte sans backtesting disponible justifie une analyse et une surveillance renforcée, pas une refonte à l'aveugle.

## 2. Indicateurs et seuils

| Indicateur | Vert | Orange | Rouge | Justification |
|---|---|---|---|---|
| PSI du score | < 0,10 | 0,10–0,25 | ≥ 0,25 | Seuils de marché usuels (Siddiqi) |
| PSI de chaque variable | < 0,10 | 0,10–0,25 | ≥ 0,25 | Idem, appliqué aux classes de la grille |
| Variation du taux de manquants d'une variable | < 5 pts | 5–10 pts | ≥ 10 pts | Signe d'un changement de collecte (cas `bureau_balance`, Phase 3) |
| Écart du taux d'acceptation à la cible (80 %) | < 5 pts | 5–10 pts | ≥ 10 pts | Impact commercial direct (D9) |
| Variation relative de la PD moyenne | < 10 % | 10–20 % | ≥ 20 % | Impact sur le coût du risque provisionné |
| Baisse du Gini (backtesting) | < 5 pts | 5–10 pts | ≥ 10 pts | Le Gini de développement est 0,513 |
| PD moyenne / taux observé | 0,85–1,15 | 0,75–0,85 ou 1,15–1,25 | hors 0,75–1,25 | Calibration globale |
| Classes rejetées au test binomial (1 %) | ≤ 1 | 2 | ≥ 3 | Calibration par classe ; 1 rejet sur 10 reste compatible avec le hasard |

## 3. Arbre de décision

| Situation | Action | Instance |
|---|---|---|
| Tout vert | Aucune | Rapport mensuel automatique |
| Indicateur orange | Analyse de la cause (variable, segment, canal) sous 1 mois | Équipe modélisation |
| Dérive rouge, backtesting non disponible | Analyse approfondie, backtesting anticipé sur les cohortes les plus anciennes | Comité des risques |
| **Gini OK, calibration rouge** | **Recalibrage** : réajuster la fonction score → PD (Platt) sur les 12 derniers mois observés ; la grille de points ne change pas | Validation interne (changement mineur) |
| **Gini rouge**, ou PSI rouge sur ≥ 3 variables, ou rupture (nouveau produit ou canal, réglementation) | **Refonte** : nouvelle chaîne Phases 2 à 9 sur données récentes | Validation interne + comité (changement majeur) |

**Pourquoi distinguer recalibrage et refonte ?** Un recalibrage corrige le niveau sans toucher l'ordre des clients : rapide (jours), changement mineur au sens de la politique de gestion des modèles. Une refonte change l'ordre : mois de travail et validation complète. Confondre les deux, c'est soit refondre inutilement, soit recalibrer un modèle qui ne discrimine plus.

## 4. Gouvernance

| Élément | Dispositif |
|---|---|
| Versionnement | Chaque version du bundle (modèle, cut-off, classes, motifs) est un modèle versionné du Model Registry MLflow, tracé jusqu'au commit git et à l'empreinte des données |
| Journal d'inférence | Une ligne JSON par décision : identifiant, version, score, classe, décision (AI Act art. 12). Les décisions sont reproductibles à partir du bundle |
| Revue périodique | Revue annuelle complète par la validation interne (EBA/GL/2020/06 : suivi des modèles d'octroi), même en l'absence d'alerte |
| Rôles | Propriétaire du modèle (risques de crédit), développeur (data science), validateur indépendant, comité d'approbation |
| Modèle de repli | Scorecard sans `EXT_SOURCE` (Gini 0,438), activable si le fournisseur des scores externes devient indisponible |

## 5. Démonstration sur deux « mois » simulés

`make monitor` applique le dispositif au bundle déployé, avec le bloc train comme référence :

| Indicateur | Mois A : bloc test (même population) | Mois B : `application_test` (nouvelle population) |
|---|---|---|
| PSI du score | 0,0002 · vert | 0,004 · vert |
| Taux d'acceptation (cible 80 %) | 80,2 % · vert | 81,9 % · vert |
| Variation de la PD moyenne | 0,1 % · vert | 5,8 % · vert |
| Variables en PSI rouge | 0 · vert | 0 · vert |
| Variables en dérive de manquants rouge | 0 · vert | **1 · rouge** (`EXT_SOURCE_1` : manquants −14 pts) |
| Backtesting : Gini | 0,505 · vert | indisponible (pas de cible) |
| Backtesting : PD / observé | 1,001 · vert | — |
| Backtesting : classes rejetées | 1 · vert | — |
| **Recommandation** | **aucune action** | **analyse approfondie et comité** |

**Lecture du mois B** : le score reste stable (PSI 0,004), mais la collecte d'`EXT_SOURCE_1` a changé (14 points de manquants en moins). Le monitoring par variable détecte ce changement alors que le monitoring du score seul l'aurait manqué. Comme la classe « manquant » d'`EXT_SOURCE_1` porte son propre risque, ce changement peut décaler la calibration sans bouger la distribution du score. D'où l'analyse et l'anticipation du backtesting, et non une refonte à l'aveugle.

## 6. Recoupement avec Evidently

`make evidently` produit un rapport HTML interactif (`reports/monitoring/evidently_drift.html`, non versionné car volumineux et régénérable) et un résumé versionné ([evidently_summary.json](../reports/monitoring/evidently_summary.json)). Le rapport porte sur les 18 variables du champion, du train complet vers `application_test`.

**Exécution isolée** : Evidently 0.7.23, sa dernière version, ne supporte pas pandas 3, version utilisée par le projet. Plutôt que de rétrograder pandas pour tout le projet et de risquer de modifier les résultats, le rapport tourne dans un environnement éphémère (`uv run --isolated`). Le script ne lit que des fichiers, sans importer le package.

| Variable | Evidently (valeurs brutes) | PSI sur les classes du modèle |
|---|---|---|
| `APP_ANNUITY_CREDIT` | **Wasserstein 0,575 : dérive** (seuil 0,1) | 0,054 : vert |
| `APP_GOODS_CREDIT` | 0,090 | 0,031 |
| `INST_LATE_SHARE` | 0,082 | 0,006 |
| 15 autres variables | < 0,08 | < 0,07 |

**Les deux mesures sont complémentaires, pas contradictoires** :
- le PSI calculé sur les classes de la grille mesure la dérive **telle que le modèle la voit**, c'est-à-dire son effet sur le score (PSI du score 0,004) ;
- Evidently, sur les valeurs brutes, montre que **l'entrée elle-même a changé** : les crédits sont 23 % plus courts (Phase 3).

Le modèle absorbe aujourd'hui ce décalage, mais c'est le signal précoce d'un changement de gamme de produits. Il justifie une revue du binning d'`APP_ANNUITY_CREDIT` au prochain recalibrage.
