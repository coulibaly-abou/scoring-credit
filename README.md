# Scoring PD d'octroi — crédit à la consommation

Système de scoring de crédit complet sur les données [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) :
- probabilité de défaut (PD) à 12 mois calibrée ;
- scorecard interprétable (champion) et LightGBM (challenger) ;
- cut-off optimisé sur le profit ;
- API, monitoring et dossier de modélisation.

Le projet est construit avec les exigences d'une direction des risques bancaire : reproductibilité au bit près, validation sans fuite, explicabilité, audit d'équité, et documentation alignée sur l'EBA/GL/2020/06, le RGPD art. 22 et l'AI Act.

**Résultats sur le bloc test** (61 502 demandes jamais vues, 8,07 % de défauts) :

| Modèle | Gini [IC 95 %] | KS | Profit à 80 % d'acceptation | Défaut des acceptés |
|---|---|---|---|---|
| **Champion — scorecard 18 variables** | **0,505** [0,491 ; 0,519] | 0,377 | 0,56 G UM | 4,90 % |
| Challenger — LightGBM monotone, 137 variables | 0,564 [0,551 ; 0,578] | 0,427 | 0,65 G UM | 4,46 % |
| Legacy simulé — logistique 5 variables | 0,223 [0,207 ; 0,239] | 0,172 | 0,20 G UM | 6,94 % |

À volume égal, le champion **multiplie le profit par 2,8** par rapport au legacy et **échange 1 484 défauts contre 470** (swap-set). La calibration est validée : PD moyenne / observé = 1,001, Hosmer-Lemeshow p = 0,07, 10 classes de risque monotones. Le score reste stable sur une population nouvelle (PSI 0,004).

## Démo et rapport

- **Rapport complet du projet** : [docs/RAPPORT.md](docs/RAPPORT.md) ([version PDF](docs/RAPPORT_scoring_credit.pdf)).
- **Application en ligne** : [scoring-credit-couly.streamlit.app](https://scoring-credit-couly.streamlit.app/) (hébergée sur Streamlit Community Cloud ; si elle est en veille, cliquer sur « Yes, get this app back up » et patienter une minute).

![Application d'aide à la décision : dossier défavorable, motifs et leviers d'amélioration](docs/img/app_defavorable.png)

## Architecture

```mermaid
flowchart LR
    subgraph Données
        K[Kaggle<br/>9 tables] -->|tailles vérifiées<br/>SHA-256| R[raw CSV]
        R -->|Parquet + contrat<br/>de schéma| I[interim]
        I -->|nettoyage, anti-fuite<br/>55 agrégats| P[table de modélisation<br/>307 507 x 185]
    end
    subgraph Modélisation
        P --> S[split par personne<br/>60/20/20]
        S --> B[binning optimal<br/>WOE / IV / sélection]
        B --> C[scorecard champion<br/>points + calibration]
        S --> G[LightGBM challenger<br/>Optuna, monotone]
        C --> E[évaluation test<br/>décision, audit]
        G --> E
    end
    subgraph Production
        C --> BU[bundle versionné<br/>MLflow Registry]
        BU --> API[FastAPI /score]
        BU --> APP[démo Streamlit]
        BU --> MON[monitoring<br/>dérive + backtesting]
    end
```

Chaque exécution est tracée dans MLflow : commit git, empreinte des données, graine et configuration.

## Démarche, phase par phase

| Phase | Contenu | Note |
|---|---|---|
| 0. Cadrage | Défaut-proxy, fenêtres, KPIs, matrice de coûts (point mort PD = 7,7 %), décisions D1 à D9 | [00_cadrage](docs/00_cadrage.md) |
| 1. Industrialisation | Package typé, configs pydantic, uv.lock, pre-commit, CI | [01_architecture](docs/01_architecture.md) |
| 2. Données & EDA | Contrôles qualité, règle point-in-time (2 fuites corrigées), 55 agrégats, reproductibilité bit à bit | [02_data_eda](docs/02_data_eda.md) |
| 3. Validation | Split par **personne** (7 % de multi-demandeurs), CV sans contamination, OOT simulé (AUC adversariale 0,96) | [03_validation](docs/03_validation.md) |
| 4. Variables | Binning monotone, WOE/IV, stabilité entre plis et sur la nouvelle population, pas à pas en CV | [04_features](docs/04_features.md) |
| 5. Champion | Logistique sur WOE, grille 600 pts = 50:1 / PDO 20, calibration Platt (PDO effectif 20,2) | [05_scorecard](docs/05_scorecard.md) |
| 6. Challenger | LightGBM sous 37 contraintes monotones, Optuna, comparaison appariée | [06_challenger](docs/06_challenger.md) |
| 7. Évaluation | IC bootstrap, Hosmer-Lemeshow, tests binomiaux par classe, PSI, segments | [07_evaluation](docs/07_evaluation.md) |
| 8. Décision | Courbe profit / acceptation, scénarios 70-80-90 %, swap-set, reject inference simulée | [08_decision](docs/08_decision.md) |
| 9. Équité | Motifs de refus, SHAP, disparate impact, proxys, arbitrages chiffrés | [09_explainability_fairness](docs/09_explainability_fairness.md) |
| 10. Déploiement | Bundle, Model Registry, FastAPI + Pydantic, Docker, Streamlit | [10_deployment](docs/10_deployment.md) |
| 11. Monitoring | Seuils vert / orange / rouge, recalibrage vs refonte, gouvernance | [11_monitoring](docs/11_monitoring.md) |
| 12. Synthèse | Fiche modèle, synthèse pour comité, Q&A | [MODEL_CARD](docs/MODEL_CARD.md), [12_synthese](docs/12_synthese.md) |

Pour un aperçu rapide sans rien installer : le [notebook de présentation](notebooks/00_presentation_resultats.ipynb) relit tous les rapports et affiche les résultats phase par phase.

## Reproduire

Prérequis : [uv](https://docs.astral.sh/uv/), git et `make` (sous Windows : Git Bash + `winget install ezwinports.make`).

```bash
make install            # Python 3.11 + versions exactes (uv.lock) + hooks pre-commit
make ci                 # ruff, black, mypy strict, 155 tests (couverture 98 %)

uv run kaggle auth login                # OAuth, aucun secret dans le dépôt
make data               # téléchargement vérifié, Parquet, contrôles, table de modélisation (~4 min)
make split shift        # découpage par personne, validation adversariale
make models             # Phases 4 à 11 (~1 h, dont 40 min d'optimisation Optuna)

make api                # http://127.0.0.1:8000/docs (définir SCORING_API_KEY avant, voir ci-dessous)
make app                # démo métier Streamlit
make mlflow-ui          # runs, métriques, artefacts, Model Registry
```

L'API exige une clé (16 caractères minimum) : sans elle, elle refuse de démarrer. Chaque client est limité à 120 requêtes par minute (`SCORING_RATE_LIMIT_PER_MIN`).

```bash
export SCORING_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
```

Exemple d'appel à l'API :

```bash
curl -X POST http://127.0.0.1:8000/score -H "X-API-Key: $SCORING_API_KEY" -H "Content-Type: application/json" -d '{
  "application_id": "A-001", "APP_GOODS_CREDIT": 0.9, "APP_ANNUITY_CREDIT": 0.05,
  "NAME_INCOME_TYPE": "Working", "NAME_EDUCATION_TYPE": "Higher education",
  "EXT_SOURCE_2": 0.35, "EXT_SOURCE_3": 0.28, "INST_DPD_MAX_12M": 8
}'
# -> score, pd, grade, decision (accepté / étude manuelle / refusé), 3 motifs, model_version
```

## Structure

```
configs/          hypothèses versionnées et validées (économie, binning, sens métier, motifs, seuils)
src/scoring/      package : data/, features/, models/, serving/, validation, evaluation,
                  decision, fairness, explain, monitoring, cli
tests/            155 tests : unitaires, propriétés statistiques, API, interface, bout en bout
docs/             cadrage, une note par phase, fiche modèle, synthèse
reports/          sorties agrégées versionnées (aucune donnée individuelle)
app/              démo Streamlit (+ requirements.txt pour l'hébergement)
data/, artifacts/ non versionnés (licence Kaggle, régénérables)
```

## Choix notables

- **Le test ne sert qu'une fois.** Sélection, hyperparamètres, calibration et cut-off sont décidés sur le train et la validation.
- **Pas de rééquilibrage des classes.** Le cut-off porte sur une PD dont la calibration est vérifiée.
- **Les manquants forment une classe de risque.** Ils ne sont jamais imputés : sans historique bureau, le défaut est de 10,1 % contre 7,7 %.
- **Le déploiement passe par une étude manuelle.** Les PD juste au-dessus du seuil vont à un analyste (AI Act art. 14, RGPD art. 22).
- **Recommandation** : champion en production, challenger en scoring parallèle 6 mois avant promotion ([06_challenger](docs/06_challenger.md) §3).

## Limites principales

- **Cible** : la cible Kaggle est un **défaut-proxy** (retards précoces), pas le défaut de l'art. 178 du CRR. Le projet n'est pas un modèle IRB.
- **Out-of-time** : aucune date calendaire, donc l'out-of-time est simulé (dérive, repondération, segments) et ne remplace pas un backtesting réel.
- **Scores externes** : les `EXT_SOURCE`, de provenance inconnue, portent environ la moitié du score et le premier motif de 100 % des refus. Un modèle de repli sans eux est fourni (Gini 0,425).
- **Équité selon l'âge** : le disparate impact des moins de 30 ans vaut 0,70. Leur risque est réellement le double, mais il est surestimé de 7 % : l'arbitrage est documenté et proposé au comité.

## Données

Les données ne sont pas incluses (licence Home Credit / Kaggle). Elles sont téléchargées par `make data`, et chaque fichier est vérifié contre la taille officielle.

---

Coulibaly Aboubakar — projet personnel, BUT Science des données.
