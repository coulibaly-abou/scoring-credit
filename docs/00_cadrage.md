# Phase 0 — Note de cadrage du modèle PD d'octroi

| Champ | Valeur |
|---|---|
| Projet | Modèle de probabilité de défaut (PD) à l'octroi — crédit à la consommation |
| Version | 1.0 |
| Date | 2026-10-26 |
| Auteur | Coulibaly Aboubakar |
| Statut | Validé (D1–D9, section 9) |

---

## 1. Nature du modèle : octroi, pas IRB

Il faut trancher ce point avant tout le reste, car il conditionne la définition du défaut, la calibration et la documentation.

| | Modèle d'octroi (ce projet) | Modèle PD IRB (réglementaire) |
|---|---|---|
| Usage | Décision accepter / refuser, tarification | Calcul des exigences en fonds propres (RWA) |
| Horizon | Défaut sur la vie du crédit ou à 12 mois depuis l'origination | 12 mois glissants, sur l'ensemble du portefeuille sain |
| Calibration | Point-in-time (PIT), proche du taux observé récent | Moyenne de long terme (central tendency) plus marge de prudence (MoC) |
| Historique | Libre | ≥ 5 ans de données (CRR art. 180) |
| Défaut | Définition interne admise | CRR art. 178 + EBA/GL/2016/07, obligatoirement |

**Position retenue** : on construit un **modèle d'octroi selon une méthodologie inspirée de l'IRB** (scorecard, rating grades, tests de calibration, PSI). On ne revendique pas la conformité IRB, parce que les données ne le permettent pas : pas de dates absolues, défaut non conforme à l'art. 178, pas de cycle économique observable. L'alignement sur une central tendency (Phase 5) sera présenté comme un **exercice méthodologique** dont la cible de long terme est une hypothèse, pas une estimation.

## 2. Définition du défaut

### 2.1 Référence réglementaire (cible théorique)
- **CRR art. 178 et EBA/GL/2016/07** : impayé de plus de 90 jours sur un montant significatif (retail : seuil absolu 100 €, seuil relatif 1 % de l'exposition), **ou** improbabilité de payer (restructuration en difficulté, procédure de surendettement, passage en perte...), avec une période probatoire de 3 mois minimum avant retour en sain.

### 2.2 Définition opérationnelle (données disponibles)
- `TARGET = 1` dans Home Credit signifie *« client en difficulté de paiement : retard de plus de X jours sur au moins une des Y premières échéances »*. **X et Y ne sont pas publiés.**
- C'est donc une cible de **défaut précoce** (early delinquency), pas un défaut bâlois. Elle est probablement plus large qu'un 90+ DPD (taux de 8,07 %, élevé pour du 90+ à 12 mois en crédit conso) et son horizon est inconnu.
- **On ne peut pas reconstruire un 90+ DPD** pour le crédit courant : `installments_payments` et `POS_CASH_balance` décrivent les crédits *antérieurs* du client, pas le prêt de la ligne `SK_ID_CURR`.

**Décision proposée** : utiliser `TARGET` telle quelle, nommée **« défaut-proxy »** dans toute la documentation, en interprétant la PD comme « probabilité de difficulté de paiement sur les premières échéances, horizon nominal 12 mois ». Cette limite est classée **majeure** dans le dossier de modélisation.

## 3. Fenêtres temporelles

```
   ──────── fenêtre d'observation ────────┤ T0 ├──── fenêtre de performance ────►
   historique bureau, previous, paiements  │ date │   défaut-proxy observé
   (DAYS_* < 0, relatifs à T0)             │ dem. │   (horizon nominal 12 mois)
```

| Élément | Définition |
|---|---|
| T0 (point d'observation) | Date de la demande courante. Toutes les variables `DAYS_*` / `MONTHS_BALANCE` y sont **relatives** (négatif = passé). |
| Fenêtre d'observation | Tout l'historique disponible avant T0, avec des agrégats sur fenêtres glissantes **6 / 12 / 24 mois / total** pour capter les tendances. |
| Règle anti-fuite | Seuls les événements **strictement antérieurs à T0** sont utilisés. Toute valeur `DAYS_*` > 0 sur un fait *réalisé* (ex. `DAYS_ENDDATE_FACT`, `DAYS_ENTRY_PAYMENT`) est exclue. Les dates *contractuelles futures* (ex. `DAYS_CREDIT_ENDDATE` > 0, échéance prévue) restent autorisées car connues à T0. Le contrôle sera automatisé et testé (Phase 2). |
| Fenêtre de performance | Imposée par la construction de `TARGET`, donc non paramétrable. |

**Limite structurante** : il n'y a **aucune date calendaire**, donc aucun échantillon out-of-time strict n'est possible. La Phase 3 devra proposer une simulation (pseudo-OOT sur un ordre proxy, ou tests de robustesse par segment) et en documenter les faiblesses.

## 4. Population, unité statistique, exclusions

### 4.1 Unité statistique
Une **demande de crédit accordée** = une ligne `SK_ID_CURR` de `application_train` (unicité à vérifier par test). Il n'existe pas d'identifiant personne : un même individu peut apparaître plusieurs fois, sans qu'on puisse le détecter.

### 4.2 Population
| Ensemble | Volume (à confirmer en Phase 2) | Rôle |
|---|---|---|
| `application_train` | 307 511 demandes, 122 colonnes, 8,07 % de défauts | Développement, validation et test (découpés en Phase 3) |
| `application_test` | 48 744 demandes, **sans cible** | Simulation de population « nouvelle » pour le PSI et le monitoring uniquement |
| `previous_application` refusées | sous-ensemble de 1,67 M lignes | Matière première pour discuter la reject inference (Phase 8) |

**Biais de sélection** : `application_train` ne contient que des crédits **accordés** par l'ancien processus. Le modèle apprend sur la population acceptée et sera appliqué à toute la population qui se présente (through-the-door). Toutes les métriques sont optimistes sur la zone historiquement refusée.

### 4.3 Segments de produit — point à trancher
`NAME_CONTRACT_TYPE` : Cash loans (~90 %) et Revolving loans (~10 %, taux de défaut plus faible).

| Option | Avantage | Inconvénient |
|---|---|---|
| **A. Modèle unique + variable produit (recommandé)** | Volume maximal, un seul modèle à maintenir | EAD et LGD différentes (le revolving demande un CCF) : la stratégie de cut-off doit être segmentée |
| B. Cash loans uniquement | Population homogène, profit simple | ~29 k demandes perdues, périmètre restreint |
| C. Deux modèles | Fidélité maximale | Revolving trop petit en défauts (~1,6 k) pour une scorecard robuste |

### 4.4 Exclusions proposées
| Règle | Justification | Volume attendu |
|---|---|---|
| `CODE_GENDER = 'XNA'` | Valeur invalide, inexploitable | 4 |
| Doublons `SK_ID_CURR` | Intégrité | 0 attendu |

Points qui **ne sont pas** des exclusions mais des traitements :
- `DAYS_EMPLOYED = 365243` (~18 %, essentiellement retraités et sans emploi) : valeur sentinelle **recodée en manquant**, avec un indicateur dédié. Cette population a un taux de défaut nettement plus bas, l'exclure serait une erreur.
- Revenus aberrants (ex. `AMT_INCOME_TOTAL` ≈ 117 M) : plafonnement ou binning, pas d'exclusion.

Pour une banque réelle, il faudrait ajouter les exclusions de politique (fraude avérée, salariés, dossiers en surendettement refusés par règle). Elles ne sont pas identifiables ici et la limite est documentée.

## 5. Indicateurs de performance

### 5.1 KPIs techniques
| KPI | Mesure | Seuil de succès (test) | Référence |
|---|---|---|---|
| Gini (= 2·AUC − 1) | Discrimination | Champion ≥ 0,50 ; challenger ≥ 0,55 | Kaggle top ≈ AUC 0,80 (Gini 0,60) avec un très lourd feature engineering |
| KS | Séparation max des distributions | ≥ 0,35 | |
| Brier score | Calibration et discrimination | < 0,0742 (score naïf p̄(1−p̄)) ; on rapporte le Brier Skill Score | p̄ = 0,0807 |
| Calibration par grade | Test binomial, PD prédite vs observée | Aucun grade rejeté à 1 % ; écart relatif ≤ 20 % | HL rapporté mais **non décisionnel** (il rejette presque toujours avec n > 100 k) |
| Monotonie des grades | Taux de défaut par grade | Strictement croissant | |
| PSI (score) | Stabilité dev → test → `application_test` | < 0,10 ; 0,10–0,25 = surveillance ; > 0,25 = action | Seuils de marché usuels |
| IC bootstrap | Robustesse du Gini | Largeur à 95 % reportée ; challenger retenu seulement si son IC ne chevauche pas celui du champion **ou** si le gain de profit est significatif | |

### 5.2 KPIs métiers
| KPI | Définition |
|---|---|
| Taux d'acceptation | % de demandes au-dessus du cut-off |
| Bad rate des acceptés | Taux de défaut-proxy parmi les acceptés |
| Profit attendu | Σ sur les acceptés de E[profit_i] (section 6) |
| Swap-set | Bascules acceptés ↔ refusés entre l'ancien et le nouveau score, avec leurs taux de défaut |

**Problème de baseline** : on n'a pas l'« ancien score ». Proposition : simuler un **scoring legacy** sous forme d'une régression logistique sur ~5 variables brutes de `application` (âge, revenu, montant, ancienneté emploi, type de contrat), sans les tables secondaires ni `EXT_SOURCE`. Le gain du nouveau système se mesure contre cette référence.

## 6. Matrice de coûts et fonction de profit

### 6.1 Hypothèses économiques
Le jeu de données ne contient ni taux d'intérêt fiable, ni durée du crédit courant, ni recouvrements. Les paramètres sont donc **posés** et testés en sensibilité.

| Paramètre | Valeur centrale | Plage de sensibilité | Justification |
|---|---|---|---|
| EAD | `AMT_CREDIT` | 0,8–1,0 × `AMT_CREDIT` | Défaut précoce : peu d'amortissement avant défaut |
| LGD | 60 % | 40–80 % | Crédit conso non garanti, recouvrements faibles. Le 45 % de la F-IRB s'applique aux expositions corporate et n'est pas transposable au retail |
| Marge nette annuelle m | 5 % de l'EAD | 3–8 % | Marge d'intérêt nette après coût de financement et frais de gestion |

### 6.2 Matrice
| | Réellement sain (0) | Réellement en défaut (1) |
|---|---|---|
| **Accepté** | + m · EAD (gain) | − LGD · EAD (**faux négatif**, perte) |
| **Refusé** | − m · EAD (**faux positif**, coût d'opportunité) | 0 |

Ratio de coûts FN/FP ≈ 0,60 / 0,05 = **12 pour 1**.

### 6.3 Règle de décision induite
E[profit_i | accepté] = (1 − PD_i) · m · EAD_i − PD_i · LGD · EAD_i > 0
⟺ **PD_i < m / (m + LGD) = 0,05 / 0,65 ≈ 7,7 %**

Conséquences :
1. Avec ces hypothèses, le seuil de PD **ne dépend pas de l'EAD**, ce qui justifie un cut-off unique sur le score. Ce ne sera plus vrai si m ou la LGD varient par produit, d'où l'option A segmentée en 4.3.
2. Le seuil (7,7 %) est **proche du taux de défaut moyen** (8,07 %). La règle « profit pur » refuserait donc une part importante des demandes, ce qui entre en tension avec l'objectif de maintenir le taux d'acceptation. L'arbitrage retenu (D9) est décrit en 6.4.
3. Ce calcul n'a de sens que si la PD est **bien calibrée**. C'est la raison pour laquelle la calibration est un critère bloquant, pas un bonus.
4. Limite : modèle à un an, sans valeur vie client (cross-sell, renouvellement), sans coût d'acquisition. Les hypothèses sont plutôt conservatrices.

### 6.4 Contrainte de taux d'acceptation (D9)
On ne fixe pas de cut-off arbitraire. On produit la **courbe profit attendu vs taux d'acceptation** (cut-off balayé de 0 à 100 %) et on retient :

| Scénario | Contrainte | Rôle |
|---|---|---|
| **Principal** | max profit sous **taux d'acceptation ≥ 80 %** | Cut-off de référence |
| Sensibilité basse | ≥ 70 % | Politique plus restrictive |
| Sensibilité haute | ≥ 90 % | Politique plus commerciale |

Pour chaque scénario, on rapporte :
- le cut-off en score et en PD ;
- le profit ;
- le bad rate des acceptés ;
- le **coût de la contrainte**, c'est-à-dire l'écart au profit maximal non contraint (le prix du volume commercial).

La courbe est croisée avec les sensibilités LGD × marge de la section 6.1.

**Précision importante** : le taux est calculé sur la population de développement, qui est déjà une population **acceptée** par l'ancien système. « 80 % » signifie donc « on conserve 80 % de ce que l'ancien système acceptait », pas 80 % des demandes entrantes. Le taux d'acceptation réel sur l'ensemble des demandes est inconnu et nécessiterait le taux de refus historique (limite liée à R3).

## 7. Cadre réglementaire et éthique — exigences traduites en livrables

| Texte | Exigence | Traduction dans le projet |
|---|---|---|
| CRR / Bâle III | Méthodologie des systèmes de notation | Rating grades, tests de calibration, documentation (méthodologie inspirée, pas une homologation IRB) |
| EBA/GL/2020/06 (octroi) | Modèles automatisés compris, explicables, monitorés, données de qualité, documentation | Scorecard champion, SHAP, plan de monitoring, contrôles qualité testés |
| RGPD art. 22 | Droit à l'intervention humaine et à une explication de la logique d'une décision automatisée | Reason codes top 3 dans l'API, procédure de recours humain documentée |
| RGPD art. 5 / 9 | Minimisation, données sensibles | Variables protégées hors modèle, conservées pour l'audit uniquement |
| Directive (UE) 2023/2225 (CCD2), art. 18 | Évaluation de solvabilité sans catégories particulières de données (art. 9 RGPD), droit à explication et intervention humaine. Application prévue à partir du 20/11/2026 | Liste des variables interdites ; reason codes |
| AI Act (règl. 2024/1689), annexe III §5(b), modifié par le Digital Omnibus IA (règl. 2026/1744, en vigueur le 27/07/2026) | Évaluation de solvabilité = système à haut risque : gestion des risques, gouvernance des données, documentation technique, journalisation, contrôle humain, robustesse | Model card, logs d'inférence, versioning MLflow. **Obligations haut risque de l'annexe III applicables au 02/12/2027** (au lieu du 02/08/2026). Le projet vise la conformité dès la conception : le report donne du temps pour la mise en conformité mais ne change pas les exigences |
| Directive 2004/113/CE et droit national | Non-discrimination fondée sur le sexe dans l'accès aux biens et services | `CODE_GENDER` exclu du modèle |

### Variables sensibles — position initiale (à confirmer en Phase 9)
| Variable | Position proposée |
|---|---|
| `CODE_GENDER` | **Exclue** du modèle, conservée pour l'audit d'équité |
| Âge (`DAYS_BIRTH`) | Débat ouvert : très prédictif et couramment utilisé en scoring, mais critère de discrimination protégé. Il faudra un modèle avec et sans âge pour mesurer le coût en performance |
| `CNT_CHILDREN`, `NAME_FAMILY_STATUS`, `CNT_FAM_MEMBERS` | Sensibles (situation familiale) : revue en Phase 9, proxies potentiels |
| `EXT_SOURCE_1/2/3` | Pas sensibles en soi, mais **scores externes opaques** (fournisseur et méthode inconnus). Risque de gouvernance, de dépendance et de proxy caché. À évaluer avec et sans |

## 8. Hypothèses, risques et critères de succès

### 8.1 Hypothèses
- H1 : `TARGET` est un proxy acceptable du défaut à 12 mois.
- H2 : la population de développement représente la population future, sous réserve du biais de sélection.
- H3 : les paramètres économiques de la section 6 sont réalistes à ± les plages indiquées.
- H4 : les variables `DAYS_*` sont correctement relatives à T0 (vérifié par tests en Phase 2).

### 8.2 Registre des risques
| # | Risque | Probabilité | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Cible non conforme à l'art. 178, horizon inconnu | Certaine | Élevé | Documenter comme limite majeure, ne pas revendiquer l'IRB |
| R2 | Pas de dates absolues, donc pas d'OOT réel | Certaine | Élevé | Pseudo-OOT et tests de stabilité par segment (Phase 3) |
| R3 | Biais de sélection (accepted only) | Certaine | Moyen-élevé | Discussion de la reject inference, prudence sur la zone refusée |
| R4 | Fuite via les tables secondaires | Moyenne | Élevé | Filtre T0 automatisé, test unitaire, revue des variables trop performantes (IV > 0,5 = suspect) |
| R5 | Dépendance aux `EXT_SOURCE` | Élevée | Moyen | Modèles avec et sans, analyse de leur contribution |
| R6 | Mémoire limitée sur poste local (bureau_balance ≈ 27 M lignes, installments ≈ 13,6 M) | Moyenne | Moyen | polars en lazy, agrégation par chunks, stockage parquet |
| R7 | Surapprentissage de l'optimisation Optuna | Moyenne | Moyen | CV imbriquée ou jeu de test intouché, budget d'essais borné |
| R8 | Données anonymisées : devise et pays inconnus | Certaine | Faible | Montants traités en unités relatives, ratios privilégiés |

### 8.3 Critères de succès (go / no-go)
1. Champion : Gini test ≥ 0,50, signes WOE tous conformes à l'intuition métier, grades monotones, PSI < 0,10.
2. Challenger retenu **seulement si** il apporte ≥ +3 pts de Gini **et** un gain de profit significatif (IC bootstrap) **et** des reason codes stables.
3. Gain de profit vs scoring legacy simulé, à taux d'acceptation égal : positif et significatif.
4. Pas de disparate impact < 0,8 sur les attributs protégés auditables, ou bien un écart documenté et justifié.
5. Pipeline reproductible : `make all` depuis un clone propre redonne les mêmes métriques (seed fixée), CI verte.
6. API : p95 < 200 ms par requête unitaire en local.

## 9. Décisions — validées le 2026-10-26
| # | Décision | Statut |
|---|---|---|
| D1 | Positionnement du modèle | Octroi, méthodologie inspirée de l'IRB, sans revendication IRB |
| D2 | Définition du défaut | `TARGET` = défaut-proxy, limite majeure |
| D3 | Périmètre produit | Option A : modèle unique + variable produit, cut-off segmenté |
| D4 | Exclusions | `XNA` uniquement, sentinelle 365243 recodée |
| D5 | Paramètres économiques | LGD 60 %, m 5 %, EAD = `AMT_CREDIT`, avec sensibilités |
| D6 | Baseline legacy | Logistique sur 5 variables brutes |
| D7 | `CODE_GENDER` | Exclu, conservé pour l'audit |
| D8 | German Credit | Non utilisé (voir ci-dessous) |
| D9 | Taux d'acceptation | Courbe profit vs acceptation ; scénario principal ≥ 80 %, sensibilités 70 % et 90 % (section 6.4). **Seuil de 80 % confirmé le 2026-10-26 après la Phase 8** (cut-off PD 11,90 %, score 545) |

D1 à D9 sont validées.

**Sur D8 (je conteste ta proposition)** : prototyper la scorecard sur German Credit (1 000 lignes, 20 variables, cible différente) apporte peu. La table `application` de Home Credit seule suffit à prototyper optbinning et la logistique en quelques minutes, sur les vraies données. On évite ainsi de mettre au point des réglages qui ne se transposent pas. Le seul usage utile serait un petit **jeu de fixtures pour les tests unitaires**, et un échantillon synthétique généré fait aussi bien.
