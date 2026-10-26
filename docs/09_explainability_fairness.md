# Phase 9 — Explicabilité et équité

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Reproduction | `make audit` (environ 25 s) |
| Sorties | [reports/audit/](../reports/audit/) : équité, proxys, arbitrage, motifs des refusés, importance SHAP |

Toutes les mesures portent sur la **décision au cut-off principal** (PD ≤ 11,9 %, 80 % d'acceptation), sur le bloc test.

## 1. Motifs de refus

**Champion : méthode des points perdus.**
- Pour chaque critère, le motif mesure l'écart entre le maximum de points possible et les points obtenus.
- Les 3 plus gros écarts donnent les 3 motifs, libellés pour le client dans [configs/reason_codes.yaml](../configs/reason_codes.yaml).
- La méthode est exacte (le score est une somme de points) et vérifiable à la main sur la grille.
- Un garde-fou **bloque l'audit**, et donc le déploiement, si une variable du modèle n'a pas de libellé : un refus non explicable n'est jamais produit.

Exemple (demande 100063, score 536, PD 15,5 %, refusée) :
1. R03 « Évaluation de solvabilité externe défavorable (source 3) », −42 points ;
2. R02 « … (source 2) », −14 points ;
3. R10 « Retards de paiement sur vos crédits au cours des 12 derniers mois », −13 points.

**Constat majeur : les scores externes monopolisent le premier motif.**

| Motif | Premier motif | Parmi les 3 motifs |
|---|---|---|
| R02 Score externe (source 2) | 57,4 % | 93,8 % |
| R03 Score externe (source 3) | 37,1 % | 90,1 % |
| R01 Score externe (source 1) | 5,5 % | 89,4 % |
| R40 Ancienneté dans l'emploi | 0 % | 9,1 % |
| R12 Utilisation du crédit renouvelable | 0 % | 8,5 % |

Pour **100 % des 12 170 refusés du test**, le premier motif est « évaluation externe défavorable ». Ce motif n'est pas actionnable par le client et n'explique pas la logique du modèle au sens du RGPD art. 22.

**Recommandations** :
1. **Exiger du fournisseur des scores externes ses propres motifs.** C'est une condition contractuelle, déjà listée en Phase 4 (risque R5).
2. **Communiquer en plus les 3 principaux motifs hors scores externes.** Le moteur le permet sans changement de méthode, en filtrant le catalogue.

**Challenger (SHAP, TreeExplainer)** : l'importance globale est dominée par les mêmes scores externes (`EXT_SOURCE_2` 7,6 % du |SHAP| total, `EXT_SOURCE_3` 6,8 %), puis par `AMT_ANNUITY`, `APP_GOODS_CREDIT` et `APP_ANNUITY_CREDIT`. **Le premier motif concorde entre champion et challenger pour 76 % des refusés par les deux.**

## 2. Équité

| Groupe | Taux observé | PD moyenne / observé | Acceptation | Acceptation des non-défaillants | Disparate impact |
|---|---|---|---|---|---|
| Femmes | 7,04 % | 1,07 | 82,7 % | 85,1 % | 1,00 |
| Hommes | 10,08 % | **0,91** | 75,4 % | 78,7 % | **0,91** |
| < 30 ans | 11,55 % | **1,07** | 62,0 % | 65,8 % | **0,70** |
| 30-49 ans | 8,55 % | 0,96 | 79,7 % | 82,8 % | 0,90 |
| ≥ 50 ans | 5,82 % | 1,04 | 89,0 % | 90,3 % | 1,00 |

Lecture critère par critère :
- **Sexe** : le disparate impact vaut 0,91, ce qui **passe la règle des 4/5**. L'écart d'acceptation (−7,3 points pour les hommes) reflète un risque observé réellement plus élevé (10,1 % contre 7,0 %). **Mais la calibration diffère** : la PD des femmes est surestimée de 7 % et celle des hommes sous-estimée de 9 %. Exclure le sexe (D7) mutualise le risque entre les deux groupes, ce qui pénalise légèrement les femmes par rapport à leur risque propre.
- **Âge** : le disparate impact des moins de 30 ans vaut 0,70, ce qui **échoue à la règle des 4/5**. Leur risque est réellement le double de celui des 50 ans et plus. Il est toutefois **surestimé de 7 %**, donc pénalisé au-delà de ce que le risque justifie. L'écart d'equal opportunity est de −24,5 points (non-défaillants acceptés à 65,8 % contre 90,3 %).
- **Incompatibilité** : parité d'acceptation et calibration par groupe sont mathématiquement incompatibles quand les taux de base diffèrent (Kleinberg et al., 2016 ; Chouldechova, 2017). Le choix est donc un arbitrage explicite, pas une optimisation.

### Proxys

La capacité des variables du modèle à reconstituer l'attribut protégé se mesure par l'AUC d'une logistique en CV à 5 plis :

| Attribut | AUC (ensemble des variables) | Variables les plus porteuses |
|---|---|---|
| Sexe (homme) | **0,73** | `OCCUPATION_TYPE` 0,68, `EXT_SOURCE_1` 0,61, `NAME_INCOME_TYPE` 0,59 |
| Âge < 30 ans | **0,82** | `DAYS_EMPLOYED` 0,72, `EXT_SOURCE_1` 0,67, `EXT_SOURCE_3` 0,63 |

Exclure l'âge et le sexe ne les fait pas disparaître : l'ancienneté dans l'emploi et les scores externes en portent une grande part.

### Arbitrage performance / équité testé

| Modèle | Gini test | Défaut des acceptés | DI sexe | DI âge | Écart equal opportunity, sexe |
|---|---|---|---|---|---|
| Champion | 0,505 | 4,90 % | 0,912 | 0,697 | −6,4 pts |
| Champion sans `OCCUPATION_TYPE` | 0,502 | 5,04 % | **0,931** | 0,693 | **−4,9 pts** |

Retirer le proxy du sexe le plus fort coûte 0,24 point de Gini et améliore l'équité selon le sexe. Il est sans effet sur l'âge, dont le proxy principal (l'ancienneté) est un critère de solvabilité légitime.

## 3. Décisions proposées au comité

| # | Proposition | Arbitrage |
|---|---|---|
| P9-1 | **Retirer `OCCUPATION_TYPE`** dans la version 1.1 du champion | −0,24 pt de Gini, DI sexe 0,91 → 0,93, motif « catégorie professionnelle » supprimé (difficile à justifier auprès d'un client) |
| P9-2 | **Âge : documenter, ne pas corriger par l'âge.** L'écart d'acceptation reflète un risque réel. Le corriger demanderait d'utiliser l'âge dans le modèle, ce que la CCD2 et la non-discrimination déconseillent. Par contre : surveillance dédiée du segment < 30 ans, et orientation de ses refus proches du seuil vers l'étude manuelle | Équité de traitement vs équité de résultat |
| P9-3 | **Motifs hors scores externes** communiqués en complément, et motifs exigés du fournisseur | Explicabilité RGPD art. 22 |
| P9-4 | Variables exclues pour raison éthique ou de politique : sexe, défauts de l'entourage (`DEF/OBS_*_SOCIAL_CIRCLE`), taux d'effort (règle de politique), métadonnées de dépôt | Déjà appliqué |

## 4. Mise en œuvre de P9-3 : motifs actionnables (v1.0.1)

L'API renvoie désormais deux listes pour toute décision non acceptée :
- `reason_codes` : les 3 principaux motifs, tous critères confondus ;
- `reason_codes_actionable` : les 3 principaux motifs **hors scores externes** (`configs/deployment.yaml`), ceux sur lesquels le client peut agir.

Premier motif actionnable des 12 170 demandes non acceptées du test :

| Motif | Part |
|---|---|
| R40 Ancienneté dans l'emploi actuel | 39,5 % |
| R12 Utilisation élevée du crédit renouvelable (12 mois) | 18,9 % |
| R31 Durée du crédit demandé | 11,1 % |
| R13 Demandes de crédit précédemment refusées | 9,8 % |
| R15 Historique de crédit limité auprès de l'établissement | 7,1 % |
| R30 Frais ou assurances financés au-delà du prix du bien | 4,4 % |
| R10 Retards de paiement sur 12 mois | 4,2 % |
| R11 Part élevée d'échéances payées en retard | 3,5 % |

**100 % des non-acceptés reçoivent au moins un motif actionnable.**

L'ancienneté dans l'emploi, premier motif actionnable, est aussi le principal proxy de l'âge (AUC 0,72 pour « moins de 30 ans ») : c'est par elle que passe l'écart d'acceptation des jeunes demandeurs. C'est un critère de solvabilité légitime (stabilité des revenus), mais l'analyste qui instruit les dossiers en étude manuelle doit savoir que ce motif pèse structurellement sur les moins de 30 ans.
