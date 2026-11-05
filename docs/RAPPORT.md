# Scoring de crédit à la consommation — rapport de projet

**Coulibaly Aboubakar** · BUT Science des données · projet personnel · novembre 2026

---

## Résumé

Ce projet construit, de la donnée brute jusqu'à une application en ligne, un système qui estime le risque qu'un emprunteur ne rembourse pas son crédit, puis propose une décision : accepter, étudier ou refuser. Il est conçu avec les exigences d'une direction des risques bancaire : résultats reproductibles, validation sans fuite d'information, décisions explicables au client, audit d'équité et plan de surveillance.

Sur 61 502 demandes que le modèle n'a jamais vues, la grille de score retenue :

- distingue nettement les bons et les mauvais payeurs (**Gini 0,505**, contre 0,223 pour le score de référence) ;
- donne des probabilités fiables (**probabilité moyenne prédite / taux observé = 1,001**) ;
- **multiplie le profit par 2,8** à volume de crédits accordés égal, en écartant 1 484 dossiers qui auraient fait défaut contre 470 ;
- justifie chaque refus par **trois motifs** compréhensibles par le client.

| Élément | Détail |
|---|---|
| Données | 307 507 demandes de crédit (Home Credit, Kaggle), 9 tables, 8,07 % de défauts |
| Modèle retenu | Grille de score de 18 variables, interprétable point par point |
| Modèle concurrent | LightGBM sous contraintes monotones, 137 variables (Gini 0,564) |
| Mise en production | API FastAPI, application Streamlit, modèle versionné dans MLflow |
| Qualité logicielle | 155 tests automatisés, couverture 98 %, intégration continue GitHub Actions |

---

## 1. Le problème

Un organisme de crédit à la consommation reçoit des demandes de prêt. Accepter un client qui ne rembourse pas coûte cher ; refuser un bon client fait perdre une marge. Il faut donc estimer, pour chaque demande, la **probabilité de défaut (PD)** à 12 mois, puis fixer un seuil de décision.

Trois contraintes rendent l'exercice exigeant :

1. **La décision doit être expliquée.** Le RGPD (article 22) et le futur règlement européen sur l'IA imposent de pouvoir motiver un refus et de garder un contrôle humain.
2. **La probabilité doit être juste, pas seulement le classement.** Le seuil est fixé sur une PD : si elle est mal calibrée, la politique de crédit l'est aussi.
3. **Le modèle doit rester fiable dans le temps.** Une population qui change doit être détectée avant de dégrader les décisions.

**Cadrage économique.** Une matrice de coûts (perte en cas de défaut, marge d'un bon crédit) donne un point mort à une PD de **7,7 %** : en dessous, accepter rapporte en moyenne ; au-dessus, cela coûte. La direction commerciale impose en plus d'accepter **80 % des demandes**.

---

## 2. Les données

Les données Home Credit Default Risk réunissent 9 tables : la demande elle-même, les crédits passés chez l'organisme, les crédits déclarés dans d'autres établissements (bureau de crédit), les échéanciers, les cartes de crédit, etc.

**Ce qui a été fait :**

- **Téléchargement vérifié** : chaque fichier est contrôlé (taille officielle, empreinte SHA-256), converti en Parquet et soumis à un contrat de schéma.
- **Contrôles qualité** automatisés : types, plages de valeurs, unicité des identifiants, cohérence entre tables.
- **Règle anti-fuite (point-in-time)** : seuls les faits connus *avant* la demande sont utilisés. Cette règle a mis au jour **deux fuites** réelles, corrigées : des mises à jour datées après la demande, et un mois de relevé à cheval sur la décision.
- **55 agrégats** construits sur l'historique (retards, utilisation des cartes, demandes refusées, encours…), sur des fenêtres de 6, 12, 24 mois et totales.
- **Les valeurs manquantes ne sont pas imputées** : elles forment une classe à part. C'est une information en soi : sans historique au bureau de crédit, le taux de défaut est de 10,1 % contre 7,7 %.

Résultat : une table de modélisation de **307 507 lignes × 185 colonnes**, reconstruite à l'identique, au bit près, à chaque exécution.

---

## 3. Une validation sans tricherie

Un modèle n'a de valeur que s'il est évalué sur des données qu'il n'a jamais vues, et dans des conditions proches de la réalité.

- **Découpage par personne.** 7 % des demandes viennent de clients qui reviennent, et leurs issues sont très liées (34 % de défaut quand une demande précédente a fait défaut, contre 8 %). Un découpage aléatoire mettrait la même personne à l'entraînement et au test. Les données sont donc séparées **par personne** : 60 % entraînement, 20 % validation, 20 % test.
- **Le test ne sert qu'une fois.** Le choix des variables, les réglages, la calibration et le seuil sont décidés sur l'entraînement et la validation uniquement.
- **Simulation d'un « hors période ».** Les données n'ont pas de dates. Une validation adversariale montre que la population à scorer est nettement différente (AUC 0,96 pour les distinguer) ; elle sert donc de population de dérive pour tester la stabilité du modèle.

---

## 4. Le modèle retenu : une grille de score

### 4.1 Sélection des variables

Chaque variable est découpée en classes (binning optimal, au moins 5 % des clients par classe, risque monotone), puis transformée en **WOE** (poids de l'évidence). Une variable est conservée si :

- elle est assez informative (**IV ≥ 0,02**) ;
- elle est stable d'un échantillon à l'autre et sur la nouvelle population ;
- elle n'est pas redondante avec une autre (corrélation < 0,70) ;
- elle améliore le modèle en validation croisée par personne.

**18 variables** sont retenues : trois notes de solvabilité externes, le comportement de remboursement passé (retards, part d'échéances en retard), l'utilisation du crédit renouvelable, les demandes refusées, les crédits en cours ailleurs, le rapport entre prix du bien et montant emprunté, la durée implicite du crédit, l'ancienneté dans l'emploi, la profession, la nature des revenus, le niveau d'études et l'âge du véhicule.

### 4.2 Du modèle aux points

Une régression logistique est ajustée sur ces 18 variables. Tous les coefficients ont le signe attendu et sont très significatifs (p < 10⁻⁶), sans colinéarité (VIF ≤ 1,34).

Les coefficients sont convertis en **points entiers** : 600 points correspondent à une cote de 50 bons payeurs pour 1 mauvais, et **20 points de plus divisent le risque par deux**. Le score d'un client est la somme de ses points : n'importe quel analyste peut le recalculer à la main.

### 4.3 Calibration

Le score est transformé en probabilité de défaut par une **calibration de Platt**, préférée à la régression isotone en validation croisée. Sur le test, la PD moyenne prédite égale le taux observé (rapport **1,001**) et le test de Hosmer-Lemeshow ne rejette pas la calibration (p = 0,07). Les clients sont répartis en **10 classes de risque** au taux de défaut strictement croissant.

---

## 5. Le modèle concurrent : LightGBM

Un modèle de gradient boosting (LightGBM) utilise 137 variables, sous **37 contraintes monotones** (par exemple : plus de retards ne peut jamais réduire le risque). Ses réglages sont optimisés avec Optuna.

| Modèle | Gini [IC 95 %] | KS | Défaut des acceptés à 80 % |
|---|---|---|---|
| **Grille de score, 18 variables (retenue)** | **0,505** [0,491 ; 0,519] | 0,377 | 4,90 % |
| LightGBM monotone, 137 variables | 0,564 [0,551 ; 0,578] | 0,427 | 4,46 % |
| Score de référence simulé, 5 variables | 0,223 [0,207 ; 0,239] | 0,172 | 6,94 % |

**Pourquoi garder la grille alors que LightGBM fait mieux ?** Le gain de LightGBM est réel et significatif (+6 points de Gini). Mais un modèle qui décide d'un crédit doit pouvoir justifier chaque refus de manière exacte et vérifiable ; la grille est publiable, ses motifs se recalculent à la main, et elle utilise 18 informations au lieu de 137. La recommandation est donc de **mettre la grille en production et de faire tourner LightGBM en parallèle pendant 6 mois**, puis de le promouvoir s'il prouve sa stabilité.

---

## 6. De la probabilité à la décision

Le seuil est choisi sur une courbe profit / taux d'acceptation, calculée sur la validation. L'optimum de profit tombe à une PD de 7,72 %, exactement sur le point mort théorique : c'est une confirmation que les probabilités sont justes.

Sous la contrainte commerciale de 80 % d'acceptation, la règle retenue est :

| Risque de défaut estimé | Décision | Part des demandes |
|---|---|---|
| ≤ 11,9 % | Accord | 80 % |
| de 11,9 % à 14,9 % | Étude par un analyste | environ 5 % |
| > 14,9 % | Avis défavorable, avec 3 motifs, relu par un analyste | environ 15 % |

Cette contrainte coûte 14 % de profit par rapport à l'optimum : c'est le prix du volume commercial, chiffré pour le comité.

**Aucun refus n'est automatique.** Les dossiers proches du seuil passent chez un analyste, conformément au RGPD et au règlement sur l'IA.

---

## 7. Explications et équité

**Motifs de refus.** Pour chaque dossier défavorable, les trois critères qui ont fait perdre le plus de points sont restitués en langage clair (« Retards de paiement sur vos crédits au cours des 12 derniers mois »). Une seconde liste exclut les notes externes, sur lesquelles le client n'a pas prise, pour lui indiquer ses vrais **leviers d'amélioration**.

**Équité.** Le sexe est exclu du modèle ; l'âge n'a pas été sélectionné. L'audit mesure pourtant les écarts de décision :

| Groupe | Disparate impact | Lecture |
|---|---|---|
| Sexe | 0,91 | Respecte la règle des 4/5 |
| Moins de 30 ans | **0,70** | Sous la règle des 4/5 |

Les moins de 30 ans ont réellement un risque deux fois plus élevé, mais le modèle le **surestime de 7 %**. La parité des décisions et la justesse des probabilités ne peuvent pas être obtenues en même temps quand les taux de défaut diffèrent : les options sont chiffrées et l'arbitrage est soumis au comité, plutôt que masqué.

---

## 8. Mise en production

- **Bundle versionné** : le modèle, ses métadonnées (seuils, motifs, schéma d'entrée) et l'empreinte du code sont enregistrés ensemble dans le **Model Registry MLflow**.
- **API FastAPI** : un appel `/score` renvoie score, PD, classe de risque, décision et motifs en **moins de 200 ms**. Les entrées sont validées par Pydantic ; chaque décision est journalisée.
- **Docker** : l'API est livrée dans une image reproductible.
- **Application Streamlit** : un outil d'aide à la décision pour l'analyste, qui appelle exactement le même service que l'API.

![Dossier accepté](img/app_accord.png)

![Dossier défavorable, avec motifs et leviers d'amélioration](img/app_defavorable.png)

---

## 9. Surveillance du modèle

Un plan de monitoring fixe **à l'avance** des seuils vert / orange / rouge :

- **chaque mois** : dérive du score et des variables (PSI), taux de valeurs manquantes, taux d'acceptation ;
- **chaque trimestre**, dès 12 mois de recul : comparaison des défauts prédits et observés (backtesting).

Les seuils disent aussi quoi faire : si seule la calibration dérive, on **recalibre** (la grille ne change pas) ; si le pouvoir de discrimination chute ou si trois variables dérivent fortement, on **refond** le modèle. Sur la nouvelle population, le score reste stable (**PSI 0,004**). Un rapport de dérive Evidently complète le dispositif.

---

## 10. Qualité logicielle

| Pratique | Mise en œuvre |
|---|---|
| Reproductibilité | Versions exactes (uv.lock), graines fixées, résultats identiques au bit près |
| Traçabilité | Chaque exécution enregistrée dans MLflow : commit git, empreinte des données, configuration |
| Configuration | Hypothèses métier versionnées et validées (pydantic) |
| Tests | 155 tests : unitaires, propriétés statistiques, API, interface, bout en bout ; couverture 98 % |
| Contrôles | Ruff, Black, mypy strict, hooks pre-commit, intégration continue GitHub Actions |

---

## 11. Limites

1. **Cible approchée.** La cible Kaggle est un défaut « proxy » (retards précoces), pas le défaut réglementaire. Le modèle sert à l'octroi, pas au calcul des fonds propres.
2. **Pas de vraie période de test.** Faute de dates, le « hors période » est simulé ; seul un backtesting réel le remplacera.
3. **Notes externes.** De provenance inconnue, elles portent environ la moitié du score. Un modèle de repli sans elles est prêt (Gini 0,425, toujours +20 points sur la référence).
4. **Biais de sélection.** Le modèle apprend sur des crédits déjà accordés. Un échantillon de contrôle est recommandé pour mesurer le risque de la zone refusée.

---

## 12. Ce que ce projet m'a appris

- **Les fuites d'information sont discrètes.** Elles ne se voient pas dans un score global ; il faut une règle écrite, testée, appliquée partout.
- **Le meilleur modèle n'est pas toujours celui qu'on déploie.** En crédit, pouvoir expliquer un refus compte autant que quelques points de performance.
- **L'équité se mesure, puis s'arbitre.** Le rôle du data scientist est de rendre l'arbitrage visible et chiffré.
- **Un modèle est un produit.** Tests, versionnement, API, surveillance : c'est ce qui sépare un notebook d'un outil utilisable par une banque.

---

## Annexes

- Notes détaillées, phase par phase : dossier [`docs/`](.) (cadrage, données, validation, variables, modèle, challenger, évaluation, décision, équité, déploiement, monitoring, synthèse).
- Fiche modèle : [`docs/MODEL_CARD.md`](MODEL_CARD.md).
- Notebook de présentation des résultats : [`notebooks/00_presentation_resultats.ipynb`](../notebooks/00_presentation_resultats.ipynb).

**Outils** : Python 3.11, polars, pandas, scikit-learn, optbinning, statsmodels, LightGBM, Optuna, SHAP, MLflow, FastAPI, Pydantic, Streamlit, Evidently, Docker, pytest, GitHub Actions.
