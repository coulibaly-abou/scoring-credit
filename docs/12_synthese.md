# Phase 12 — Synthèse et valorisation

## 1. Synthèse pour le comité des risques (une page)

**Décision demandée** : approuver la mise en production du champion `pd-octroi-champion` v1, avec le challenger en scoring parallèle pendant 6 mois.

| Ce que l'on gagne | Mesure (bloc test, jamais vu) |
|---|---|
| Discrimination | Gini 0,505, contre 0,223 pour le score actuel simulé (+28 pts) |
| Profit à 80 % d'acceptation | × 2,8 (0,56 contre 0,20 G UM sur 61 500 demandes) |
| Défaut des acceptés à 80 % | 4,9 %, contre 6,9 % |
| Échange de dossiers | 1 484 défauts sortis contre 470 entrés, à volume constant |
| Calibration | PD moyenne / observé = 1,001 ; 10 classes de risque monotones |

**Règle de décision proposée** :

| PD | Décision | Part des demandes |
|---|---|---|
| ≤ 11,9 % | acceptation | 80 % |
| 11,9 % à 14,9 % | étude manuelle | environ 5 % |
| > 14,9 % | refus, avec 3 motifs | environ 15 % |

Sous la contrainte des 80 %, le profit est inférieur de 14 % à l'optimum (65 % d'acceptation) : c'est le prix du volume commercial.

**Ce qui demande une décision du comité** :
1. **Contrainte d'acceptation de 80 %** : **confirmée le 2026-10-26**. Elle n'est rentable que si la marge nette dépasse 3 % : la condition reste à vérifier avec la finance.
2. **Scores externes** : ils portent la moitié du score et le premier motif de tous les refus. Il faut un contrat de données avec le fournisseur, et ses propres motifs.
3. **Moins de 30 ans** : ils sont acceptés à 62 %, contre 89 % pour les 50 ans et plus (DI 0,70). Leur risque est réellement le double, mais surestimé de 7 %. Proposition : surveillance dédiée, sans utiliser l'âge.
4. **`OCCUPATION_TYPE`** : la retirer en v1.1 (−0,24 pt de Gini, meilleure équité selon le sexe).

**Risques résiduels** : la cible est un défaut-proxy ; le modèle est appris sur des crédits acceptés ; l'out-of-time n'est que simulé. Un backtesting réel est prévu dès la première cohorte à 12 mois, avec des seuils de recalibrage et de refonte définis à l'avance.

## 2. Pitch d'entretien (2 minutes)

> J'ai construit de bout en bout un système de scoring de crédit à la consommation, comme dans une direction des risques : de la donnée brute jusqu'à une API, avec un dossier de modélisation prêt pour la validation.
>
> Sur les 300 000 demandes de Home Credit, j'ai d'abord sécurisé la donnée. J'ai trouvé et corrigé deux fuites temporelles, et j'ai rendu toute la chaîne reproductible au bit près, ce qui m'a obligé à traquer l'ordre de sommation des flottants.
>
> J'ai ensuite repéré que 7 % des demandes venaient de personnes qui reviennent, et que la population de test était en réalité une autre période. J'ai donc découpé les données par personne et simulé un out-of-time.
>
> Le modèle principal est une scorecard de 18 variables, interprétable point par point, avec un Gini de 0,50. Je l'ai mise en concurrence avec un LightGBM sous contraintes monotones, qui fait 0,56. J'ai recommandé de garder la scorecard en production et de faire tourner le LightGBM en parallèle, parce qu'un modèle à 137 variables doit prouver sa stabilité avant de décider de crédits.
>
> Le cut-off est optimisé sur le profit : à volume égal, le profit est multiplié par 2,8 par rapport au score de départ. J'ai aussi audité l'équité, ce qui a fait ressortir un vrai sujet sur les moins de 30 ans, que j'ai chiffré et soumis comme arbitrage plutôt que de le cacher.
>
> Le tout tourne en API FastAPI sous 200 ms, versionné dans MLflow, avec 133 tests et un plan de monitoring qui distingue recalibrage et refonte.

## 3. Résumé pour le CV

**Scoring de crédit (PD) de bout en bout** — Python, scikit-learn, optbinning, LightGBM, Optuna, MLflow, FastAPI, Docker
- Scorecard 18 variables (Gini 0,50) et challenger LightGBM monotone (Gini 0,56) sur 307 k demandes ; profit × 2,8 face au score de référence à volume égal.
- Validation sans fuite : découpage par personne, out-of-time simulé (validation adversariale), reproductibilité bit à bit, 133 tests (couverture 98 %).
- Cut-off optimisé sur le profit, audit d'équité (disparate impact, proxys), motifs de refus RGPD ; API < 200 ms, monitoring PSI et backtesting.

## 4. Post LinkedIn

> J'ai terminé un projet personnel qui m'a beaucoup appris : un système de scoring de crédit complet, construit avec les exigences d'une banque.
>
> Trois leçons :
>
> 1. **Les fuites sont discrètes.** Des mises à jour datées après la demande, un mois de relevé à cheval sur la décision : invisibles dans un score global, mais réelles.
> 2. **Le meilleur modèle n'est pas toujours celui qu'on déploie.** Mon LightGBM bat ma scorecard de 6 points de Gini. Je recommande pourtant la scorecard en production, et le LightGBM en parallèle le temps de prouver sa stabilité. En crédit, un modèle doit pouvoir expliquer chaque refus.
> 3. **L'équité se mesure, puis s'arbitre.** Le modèle accepte moins les moins de 30 ans. Leur risque est réellement plus élevé, mais un peu surestimé. J'ai chiffré l'arbitrage plutôt que de le masquer.
>
> Code, documentation et fiche modèle sur GitHub. #DataScience #CreditRisk #MLOps

## 5. Dix questions d'expert et réponses

**1. Pourquoi une scorecard comme champion, alors que LightGBM fait 6 points de Gini de plus ?**
Le gain est réel et significatif (IC apparié [+5,2 ; +6,7]). Mais le champion décide de crédits sous l'AI Act et le RGPD art. 22 : sa grille est publiable, ses motifs sont exacts et vérifiables à la main, et il consomme 18 attributs au lieu de 137. Le challenger tourne en parallèle 6 mois ; il est promu si ses motifs SHAP restent stables et si le backtesting des premières cohortes confirme le gain. Le coût d'opportunité est chiffré (environ 1 460 UM par demande).

**2. Comment avez-vous évité les fuites ?**
Par une règle point-in-time écrite en un seul endroit et testée : un fait réalisé après la demande est neutralisé, une date contractuelle prévue est conservée. Le mois de la demande est retiré des tables mensuelles. Ensuite, un filtre d'AUC univariée ≥ 0,70 sert de détecteur, et tout préprocessing est réappris dans chaque pli de CV ; un test reproduit le piège d'Ambroise et McLachlan.

**3. Pourquoi un découpage par personne ?**
7 % des demandes viennent de personnes qui reviennent, et leurs issues sont fortement corrélées (34 % de défaut conditionnel contre 8 %). Le biais global d'un split aléatoire est faible (0,0003 d'AUC), mais réel sur ce segment (0,009). La correction ne coûte rien, donc on la fait.

**4. Pas de dates : comment parler d'out-of-time ?**
Je ne prétends pas en avoir. J'ai vérifié qu'aucune date n'était reconstructible (identifiants aléatoires, Spearman 0,016). J'ai ensuite simulé l'out-of-time par la dérive sur une population réellement différente (AUC adversariale 0,96), une évaluation repondérée (taille effective 6 476) et des stress tests par segment. Seul un backtesting réel remplacera tout cela.

**5. Pourquoi ne pas rééquilibrer les classes ?**
La décision repose sur un seuil de PD (point mort 7,7 %). Rééquilibrer déforme les probabilités, et 24 000 défauts suffisent largement. La preuve : l'optimum de profit empirique tombe à 7,72 %, exactement sur le point mort théorique.

**6. Comment justifiez-vous la calibration ?**
La calibration porte sur le score affiché, pas sur le logit : deux clients de même score ont la même PD. Platt l'emporte sur l'isotone en CV dans le bloc validation. Hosmer-Lemeshow ne rejette pas (p = 0,07, à n = 61 500), une seule des 10 classes est rejetée au test binomial (sens prudent), et le PDO effectif mesuré vaut 20,2 pour 20 visé.

**7. Que faites-vous du biais de sélection ?**
Je l'ai mesuré par simulation : sur ces données, il est négligeable, et le parcelling « prudent » dégrade la calibration de 24 à 50 % sans gain. Je n'applique donc pas de reject inference. Je recommande un échantillon de contrôle (1 à 2 % de la zone refusée, perte plafonnée), seul moyen de mesurer le vrai risque.

**8. Le modèle est-il équitable ?**
Selon le sexe, il passe la règle des 4/5 (DI 0,91), mais la calibration diffère (femmes surestimées de 7 %). Selon l'âge, il échoue (DI 0,70 pour les moins de 30 ans). Leur risque est réellement le double, mais surestimé de 7 %. La parité et la calibration ne peuvent pas être satisfaites ensemble quand les taux diffèrent : je chiffre les options et je laisse l'arbitrage au comité.

**9. Que se passe-t-il si le fournisseur des scores externes disparaît ?**
Un modèle de repli sans `EXT_SOURCE` est entraîné, calibré et versionné (Gini test 0,425, encore +20 pts sur le legacy). Le monitoring suit séparément les manquants de ces variables : c'est exactement ce qui a déclenché l'alerte rouge sur la population simulée du mois B.

**10. Comment savez-vous qu'il faut recalibrer plutôt que refondre ?**
Grâce à des seuils fixés à l'avance. Si la calibration est en rouge et le Gini préservé, on recalibre : on réajuste score → PD, la grille ne change pas, c'est un changement mineur. Si le Gini perd 10 points, ou si au moins 3 variables ont un PSI en rouge, on refond le modèle, ce qui est un changement majeur soumis à validation complète.
