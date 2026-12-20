# Phase 10 — Déploiement

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Reproduction | `make bundle` (bundle + Model Registry MLflow), `make api`, `make app`, `docker build -t scoring-api .` |
| Configuration | [configs/deployment.yaml](../configs/deployment.yaml) |

## 1. Architecture de service

```
 tables brutes ──► scoring.features (même code qu'en développement) ──► 18 attributs
                                                                          │
                          ┌───────────────────────────────────────────────┘
                          ▼
   POST /score ─► Pydantic (types, bornes, modalités) ─► ScoringService ─► score, PD, classe,
                                                          (bundle figé)     décision, 3 motifs
                                                               │
                                       journal d'inférence JSON (AI Act art. 12)
```

**Le bundle** (`artifacts/bundle/`) fige tout ce qui détermine une décision :

| Élément | Source |
|---|---|
| Binnings, coefficients, calibration (`model.joblib`) | Phases 4-5 |
| Bornes de score et PD des classes de risque | Phase 7 |
| Cut-off PD (scénario ≥ 80 %, D9) et bande d'étude manuelle | Phase 8, `deployment.yaml` |
| Catalogue des motifs de refus | [configs/reason_codes.yaml](../configs/reason_codes.yaml) |
| Version `pd-octroi-champion-AAAAMMJJ-<commit>`, commit git, Gini de test | `metadata.json` |

Le bundle est **enregistré dans le Model Registry MLflow** comme modèle `pyfunc` (`pd-octroi-champion`, versions numérotées). Un `mlflow.pyfunc.load_model("models:/pd-octroi-champion/<version>")` reproduit exactement les décisions de l'API.

## 2. Décision et contrôle humain

| PD calibrée | Décision | Motifs fournis |
|---|---|---|
| ≤ cut-off | **accepté** (automatique) | aucun |
| entre le cut-off et cut-off × 1,25 | **étude manuelle** par un analyste | les 3 principaux |
| au-delà | **refusé**, avec possibilité de recours humain | les 3 principaux |

**Pourquoi une bande d'étude manuelle ?**
- *Réglementation :* l'AI Act (art. 14, contrôle humain des systèmes à haut risque) et le RGPD (art. 22, droit de ne pas faire l'objet d'une décision fondée exclusivement sur un traitement automatisé) imposent qu'un humain puisse intervenir. Les décisions les plus incertaines, juste au-dessus du seuil, sont celles où son jugement apporte le plus.
- *Statistique :* juste au-dessus du seuil, le profit attendu d'un client est proche de zéro (cadrage §6.3). L'analyste y ajoute l'information hors modèle : justificatifs, charges réelles, situation des chômeurs (Phase 4, §1.1).

## 3. API

| Endpoint | Rôle |
|---|---|
| `GET /health` | disponibilité (sonde Docker) |
| `GET /model` | version, cut-off, nombre de classes, Gini de test, commit |
| `POST /score` | une demande, renvoie `score`, `pd`, `grade`, `grade_pd`, `decision`, `reason_codes`, `model_version` |
| `POST /score/batch` | jusqu'à 1 000 demandes |

**Accès** :
- tous les endpoints sauf `/health` exigent l'en-tête `X-API-Key`. La clé est lue dans `SCORING_API_KEY` (16 caractères minimum) et comparée en temps constant ;
- **sans clé valide, l'API refuse de démarrer** : on ne peut pas la lancer sans protection par oubli ;
- chaque adresse cliente est limitée à 120 requêtes par minute (`SCORING_RATE_LIMIT_PER_MIN`). Au-delà, l'API renvoie une erreur 429. Le compteur est en mémoire et propre à chaque worker : derrière un répartiteur de charge, il faut le déplacer dans la passerelle ou dans Redis ;
- les messages d'erreur ne renvoient jamais la clé.

**Validation des entrées (Pydantic, `extra="forbid"`)** :
- les variables du formulaire sont obligatoires, celles de l'historique facultatives (une absence tombe dans la classe « manquant », dont le risque a été mesuré) ;
- les bornes rejettent les valeurs impossibles (part > 1, ancienneté positive), les modalités inconnues et les champs non prévus ;
- toute violation renvoie une **erreur 422 explicite**, plutôt qu'un score calculé sur une donnée corrompue.

Un test vérifie que **le schéma de l'API couvre exactement les 18 variables du champion**. Une refonte du modèle sans mise à jour du schéma casse donc la CI.

**Latence** : un test d'intégration mesure le p95 d'une requête unitaire et vérifie qu'il est < 200 ms (critère du cadrage §8.3). L'en-tête `X-Process-Time-Ms` expose la durée de chaque requête.

## 4. Conteneur

[Dockerfile](../Dockerfile) :
- image `python:3.11-slim` ;
- dépendances installées depuis `uv.lock` (`--locked --no-dev`) ;
- bundle copié dans l'image, donc **une image = une version de modèle** ;
- utilisateur non privilégié, `HEALTHCHECK` sur `/health`, 2 workers uvicorn ;
- la clé est passée au lancement (`docker run -e SCORING_API_KEY=...`), jamais écrite dans l'image.

**Limite** : Docker n'est pas installé sur le poste de développement, donc l'image n'a pas été construite localement. La construction est à ajouter à la CI (job `docker build` + test `/health`) dès qu'un runner Docker est disponible.

## 5. Démo métier

`make app` lance [app/streamlit_app.py](../app/streamlit_app.py). Un conseiller y simule une demande et lit la décision, le score, la PD, la classe, les motifs communicables au client et le détail des points par critère. La démo appelle **le même `ScoringService`** que l'API : elle ne contient aucune logique de scoring.

## 6. Limites

- **Le service reçoit les 18 attributs déjà calculés.** En production, leur calcul depuis le bureau et l'historique doit utiliser `scoring.features`, le code même du développement (risque de training/serving skew sinon). Un feature store ou un service de calcul dédié reste à construire.
- **Le modèle servi est le champion (scorecard)**, conformément à la recommandation de la Phase 6. Le challenger est versionné dans MLflow mais non exposé.
- **Pas d'authentification sur l'API** : à placer derrière la passerelle d'API de la banque (mTLS ou OAuth2), hors périmètre du projet.
