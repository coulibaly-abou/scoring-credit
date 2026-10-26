# Phase 8 — Stratégie de décision

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Reproduction | `make decide` (environ 20 s) |
| Sorties | [reports/decision/](../reports/decision/) : courbes de profit, sensibilités, swap-sets, reject inference, figures |

**Méthode** :
- chaque cut-off est **choisi sur la validation**, puis **appliqué tel quel au test** : les profits annoncés sont hors échantillon ;
- profit à un an : (1 − défaut) · 5 % · EAD − défaut · 60 % · EAD, avec EAD = montant du crédit ;
- le montant est en unités monétaires (UM), la devise étant inconnue.

## 1. Courbe profit / taux d'acceptation

![Profit](../reports/decision/figures/profit_curve.png)
![Taux de défaut](../reports/decision/figures/bad_rate_curve.png)

**Sans contrainte**, le profit du champion culmine à **65 % d'acceptation, au seuil de PD 7,72 %**. C'est exactement le point mort théorique m / (m + LGD) = 7,69 % du cadrage : la calibration est assez bonne pour que la théorie et l'optimum empirique coïncident.

## 2. Scénarios (D9)

> **Décision du 2026-10-26 : le seuil de 80 % d'acceptation est confirmé.** Le cut-off de production est une PD de **11,90 %** (score 545), figé dans le bundle. Sur le test, il donne 80,2 % d'acceptation et 4,90 % de défaut parmi les acceptés. **Condition associée** : la contrainte n'est rentable qu'avec une marge nette d'au moins 5 % (§3). Un recalcul du cut-off est requis si la finance révise la marge ou la LGD.


Valeurs mesurées sur le test, cut-off fixé sur la validation :

| Modèle | Scénario | Acceptation | Cut-off PD (score) | Défaut des acceptés | Profit (G UM) | Coût de la contrainte (G UM, validation) |
|---|---|---|---|---|---|---|
| Champion | sans contrainte | 64,8 % | 7,72 % (559) | 3,79 % | 0,64 | — |
| Champion | **≥ 80 % (principal)** | **80,2 %** | **11,90 % (545)** | **4,90 %** | **0,56** | **0,09 (−14 %)** |
| Champion | ≥ 70 % | 70,9 % | 9,03 % (554) | 4,19 % | 0,62 | 0,01 |
| Champion | ≥ 90 % | 90,6 % | 17,91 % (531) | 6,17 % | 0,37 | 0,24 (−37 %) |
| Challenger | ≥ 80 % | 79,9 % | 11,80 % | 4,46 % | 0,65 | 0,07 |
| Legacy | ≥ 80 % | 80,0 % | 10,79 % | 6,94 % | 0,20 | 0,08 |

**À taux d'acceptation égal (80 %), le champion multiplie le profit du legacy par 2,8**, avec 2 points de défaut en moins parmi les acceptés. Passer de 80 % à 70 % d'acceptation ne coûte presque rien en profit (0,01 G UM). Passer à 90 % en coûte 37 %.

## 3. Sensibilités (champion, validation)

| LGD \ marge | 3 % | 5 % | 8 % |
|---|---|---|---|
| 40 % | 58 % | 75 % | 89 % |
| 60 % | 49 % | **65 %** | 75 % |
| 80 % | 39 % | 51 % | 70 % |

Le tableau donne l'acceptation optimale (EAD = 100 % du montant ; un facteur 0,8 ne change pas l'optimum).

**Point d'alerte** : avec une LGD de 60 % et une marge de 3 %, ou une LGD de 80 % et une marge ≤ 3 %, imposer 80 % d'acceptation rend le portefeuille **déficitaire** (−0,01 et −0,31 G UM). La contrainte commerciale n'est tenable qu'avec une marge nette d'au moins 5 %. Les hypothèses économiques (D5) sont donc une donnée de premier ordre à valider avec la finance.

## 4. Swap-set (test, 80 % d'acceptation)

| Case | Champion vs legacy : part | Taux de défaut | Challenger vs champion : part | Taux de défaut |
|---|---|---|---|---|
| Acceptés par les deux | 67,9 % | 4,62 % | 74,9 % | 4,13 % |
| **Swap-in** (nouveau seul) | 12,1 % | **6,32 %** | 5,1 % | 9,35 % |
| **Swap-out** (ancien seul) | 12,1 % | **19,95 %** | 5,1 % | 15,82 % |
| Refusés par les deux | 7,9 % | 22,23 % | 14,9 % | 24,79 % |

Le champion fait sortir 7 438 demandes à 20 % de défaut et entrer autant de demandes à 6,3 %. **À volume constant, il échange 1 484 défauts contre 470.**

## 5. Biais de sélection et reject inference

**Le problème** : le modèle apprend sur des crédits accordés, mais il s'appliquera à toutes les demandes. L'issue des refusés est inconnue, ce qui empêche de mesurer directement le biais.

**L'expérience** :
- on simule une politique historique qui refusait les 20 % les plus risqués selon le legacy ;
- on « oublie » l'issue de ces demandes ;
- on compare les corrections sur le test complet.

| Méthode | Gini global | Gini zone refusée | PD / observé, zone refusée |
|---|---|---|---|
| Oracle (toutes les issues) | 0,505 | 0,451 | 1,01 |
| **Acceptés seuls** (aucune correction) | 0,505 | 0,449 | **1,02** |
| Augmentation (1 / P(acceptation)) | 0,504 | 0,449 | 1,04 |
| Parcelling, facteur 1 | 0,505 | 0,449 | 0,99 |
| Parcelling, facteur 1,5 | 0,501 | 0,447 | **1,24** |
| Parcelling, facteur 2 | 0,495 | 0,444 | **1,50** |

**Lecture** :
- Ici, **le biais de sélection est négligeable**. Les variables WOE couvrent bien la zone refusée, et la politique simulée (le legacy, Gini 0,22) était trop peu discriminante pour tronquer fortement la population.
- **Le parcelling « prudent » dégrade la calibration** sans gain de discrimination. Le facteur d'inflation est arbitraire et non vérifiable : c'est la limite principale de la méthode.
- **L'augmentation** suppose un recouvrement entre acceptés et refusés. Avec une politique déterministe, ce recouvrement n'existe pas pour les variables de la politique : la méthode ne peut pas extrapoler.

**Décision** : aucune correction n'est appliquée. La vraie mesure viendra d'un **échantillon de contrôle** : accepter une petite part aléatoire (1 à 2 %) des demandes sous le cut-off, avec un plafond de perte. C'est le seul moyen de connaître le risque réel de la zone refusée.

**Limite de l'expérience** : la politique simulée est simple et connue. Un historique réel mêle règles, dérogations humaines et refus du client lui-même.
