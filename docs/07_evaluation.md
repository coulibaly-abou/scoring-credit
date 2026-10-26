# Phase 7 — Évaluation finale (bloc test)

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Reproduction | `make evaluate` (environ 4 min) |
| Sorties | [reports/evaluation/](../reports/evaluation/) : rapport, classes, segments, PSI par variable, figures |

Le bloc test (61 502 demandes, 8,07 % de défauts) est utilisé **ici pour la première fois** :
- les classes de risque sont construites sur le train ;
- leurs PD sont fixées sur la validation ;
- le test n'est lu qu'ensuite.

## 1. Discrimination

| Modèle | Gini [IC bootstrap 95 %, 1 000 tirages] | AUC | KS |
|---|---|---|---|
| Challenger LightGBM | **0,564** [0,551 ; 0,578] | 0,782 | 0,427 |
| **Champion scorecard** | **0,505** [0,491 ; 0,519] | 0,752 | 0,377 |
| Repli sans `EXT_SOURCE` | 0,425 [0,411 ; 0,439] | 0,713 | 0,313 |
| Legacy simulé | 0,223 [0,207 ; 0,239] | 0,612 | 0,172 |

Écarts appariés :
- challenger − champion : **+0,060 [+0,052 ; +0,067]** ;
- champion − legacy : **+0,282 [+0,265 ; +0,298]** ;
- champion − repli : +0,080 [+0,070 ; +0,090].

**Lecture honnête du critère de succès (Gini ≥ 0,50)** : le champion le remplit **en valeur ponctuelle**, mais pas à 95 % de confiance (borne basse 0,491). Le Gini est passé de 0,513 en validation à 0,505 en test : l'écart reste dans l'incertitude d'échantillonnage.

![ROC](../reports/evaluation/figures/roc.png)
![CAP](../reports/evaluation/figures/cap.png)

## 2. Calibration

| Modèle | Brier | Brier Skill | PD moyenne / observé | Hosmer-Lemeshow χ² (8 ddl) | p |
|---|---|---|---|---|---|
| Challenger | 0,0665 | 0,105 | 1,001 | 11,6 | 0,17 |
| Champion | 0,0686 | 0,075 | 1,001 | 14,3 | 0,07 |
| Repli | 0,0705 | 0,050 | 1,005 | 16,1 | 0,04 |
| Legacy | 0,0734 | 0,011 | 1,001 | 13,9 | 0,08 |

- **Hosmer-Lemeshow ne rejette pas la calibration du champion à 5 %**, ce qui est remarquable à n = 61 500, taille à laquelle ce test rejette presque toujours.
- Le repli est rejeté de justesse (p = 0,04).

![Fiabilité](../reports/evaluation/figures/reliability.png)

## 3. Classes de risque du champion

| Classe | Part | Taux observé | PD de classe | p binomial |
|---|---|---|---|---|
| 1 | 8,1 % | 1,06 % | 1,13 % | 0,74 |
| 2 | 14,6 % | 2,24 % | 2,17 % | 0,64 |
| 3 | 13,6 % | 3,36 % | 3,36 % | 1,00 |
| 4 | 8,2 % | 3,62 % | 4,40 % | **0,006** |
| 5 | 12,4 % | 5,57 % | 5,61 % | 0,90 |
| 6 | 12,8 % | 7,91 % | 7,60 % | 0,29 |
| 7 | 7,7 % | 9,93 % | 9,90 % | 0,94 |
| 8 | 10,2 % | 13,97 % | 13,12 % | 0,05 |
| 9 | 7,3 % | 19,74 % | 19,07 % | 0,26 |
| 10 | 5,1 % | 30,96 % | 32,96 % | 0,02 |

- **Classes** : 10, toutes ≥ 5 % ; **taux observés strictement croissants** ; de 1,1 % à 31 %, soit un rapport de 29.
- **Test binomial** : 1 classe rejetée à 1 % (classe 4), **dans le sens prudent** (PD surestimée de 0,8 point). Le challenger a lui aussi 10 classes monotones, et aucune n'est rejetée.

![Classes](../reports/evaluation/figures/grades_champion.png)

## 4. Stabilité

| Indicateur | Champion | Challenger |
|---|---|---|
| PSI du score, train → test | 0,0002 | 0,0002 |
| PSI du score, train → `application_test` | 0,004 | 0,006 |
| PSI maximal d'une variable, train → `application_test` | 0,064 (`EXT_SOURCE_1`) | — |

Malgré une AUC adversariale de 0,96 entre train et `application_test` (Phase 3), **le score reste stable**. Les ruptures portent sur des variables que le champion n'utilise pas, ou dont le binning absorbe le décalage.

**Repondération vers la nouvelle population** (taille effective 6 476) :

| Modèle | Gini | Lecture |
|---|---|---|
| Champion | 0,489 | baisse de 1,6 point |
| Challenger | 0,568 | stable |

Le taux de défaut repondéré (7,46 %) est inférieur à la PD moyenne repondérée (7,98 %) : sur la nouvelle population, **le modèle serait légèrement prudent**.

## 5. Performance et calibration par segment (champion)

| Segment | n | Taux observé | PD moyenne | Gini |
|---|---|---|---|---|
| Tous | 61 502 | 8,07 % | 8,08 % | 0,505 |
| Revolving | 5 854 | 5,47 % | 6,79 % | 0,534 |
| **Sans historique bureau** | 8 857 | **10,49 %** | **8,95 %** | 0,480 |
| Retraités | 11 174 | 5,52 % | 5,57 % | 0,449 |
| **Moins de 30 ans** | 9 053 | 11,55 % | 12,40 % | 0,445 |
| 50 ans et plus | 20 738 | 5,82 % | 6,03 % | 0,461 |
| **Femmes** | 40 550 | 7,04 % | 7,50 % | 0,512 |
| **Hommes** | 20 952 | 10,08 % | 9,19 % | 0,475 |

Trois écarts de calibration à suivre :
- **sans historique bureau** : risque **sous-estimé** de 15 %. C'est un segment à surveiller en priorité, sous-calibré parce que le manquant est traité par une classe moyenne ;
- **revolving** : surestimé de 24 %, donc prudent ;
- **femmes et hommes** : surestimé de 7 % et sous-estimé de 9 %, conséquence de l'exclusion du sexe (D7). Voir la Phase 9.

Le challenger est mieux calibré par segment : écarts ≤ 5 %, sauf pour les moins de 30 ans.
