# Phase 1 — Architecture et industrialisation

| Champ | Valeur |
|---|---|
| Version | 1.0 |
| Date | 2026-10-26 |
| Statut | Livré, en attente de validation |

## 1. Chaîne de traitement

```
Kaggle ──download──► data/raw/*.csv + MANIFEST.json (SHA-256)
                          │ convert (polars, lecture en flux, inférence sur fichier complet)
                          ▼
                     data/interim/<table>.parquet ──validate──► contrat configs/schemas/<table>.yaml
                          │ (Phase 2) agrégation client, contrôles métier
                          ▼
                     data/processed/ ──► modèles (Phases 4-6) ──► MLflow (sqlite + mlartifacts/)
```

Les couches sont strictement séparées :
- `raw` est immuable ;
- `interim` est une conversion fidèle, sans aucun nettoyage ;
- `processed` contient les données transformées, régénérables depuis le code.

Cette séparation permet de remonter de n'importe quelle donnée modélisée jusqu'au fichier source.

## 2. Décisions d'architecture

Chaque décision est justifiée sur deux plans : technique (Tech) et audit/métier (Audit).

| # | Décision | Alternative écartée | Justification |
|---|---|---|---|
| A1 | **uv** + `uv.lock` + `.python-version` (3.11) | conda, pip + requirements.txt | Tech : résolution déterministe multi-plateforme, environnement recréé en quelques secondes, intégration CI native. Audit : le lockfile fige les versions exactes, condition pour qu'un validateur reproduise les métriques. La conda locale du poste est en outre cassée hors activation. |
| A2 | Package `src/scoring` installé, CLI `scoring` | Scripts et notebooks | Tech : imports identiques en test, en CI et en API. Audit : le code exécuté est le code testé, et non une cellule de notebook. |
| A3 | Configuration YAML validée par pydantic (`extra="forbid"`, objets figés) | Constantes Python, dict brut | Tech : une faute de frappe dans une clé échoue au chargement au lieu d'être ignorée. Audit : les hypothèses économiques (LGD, marge, D9) sont un paramètre versionné et contrôlé, pas une valeur codée en dur. |
| A4 | **Contrat de schéma figé** (`configs/schemas/*.yaml`) + contrôles de clé et de cible | pandera, Great Expectations | Tech : environ 100 lignes, sans dépendance lourde, couvert à 98 % par les tests. Audit : toute dérive de la source (colonne disparue, type changé) bloque le pipeline. Pandera reste envisageable en Phase 2 si les règles deviennent nombreuses. |
| A5 | **Manifeste SHA-256** des fichiers bruts, son empreinte étant attachée à chaque run | DVC | Tech : DVC n'apporte un vrai gain qu'avec un stockage distant partagé, que nous n'avons pas. Audit : le manifeste suffit à prouver sur quelles données exactes un modèle a été entraîné. DVC deviendra pertinent si une équipe partage les données. |
| A6 | MLflow sur **SQLite** local | Store fichier `mlruns/`, serveur distant | Tech : aucun serveur à lancer, et le Model Registry (nécessaire en Phase 10) est supporté par SQLite, pas par le store fichier. Audit : chaque run porte le commit git, l'état dirty, l'empreinte des données, la graine et la configuration complète. |
| A7 | Graines : `set_global_seed` pour l'état global, `make_rng` et graines explicites pour notre code ; `PYTHONHASHSEED=0` exporté par le Makefile et la CI | Graine globale seule | Tech : l'état global ne protège pas contre l'ordre d'exécution, d'où une graine explicite par composant. `PYTHONHASHSEED` n'agit qu'au démarrage de l'interpréteur. |
| A8 | Ruff (lint) + black (formatage) + mypy strict, via pre-commit en mode `uv run` | `ruff format` seul | Stack imposée. `ruff format` remplacerait black, pour un outil de moins ; à trancher. Les hooks utilisent les versions de `uv.lock`, donc pas de divergence entre local et CI. |
| A9 | CI sans données réelles : contrôles qualité testés sur données synthétiques ; validation des vraies tables en local (`make data-validate`) | Télécharger Kaggle en CI | Tech : 690 Mo par exécution, secret Kaggle exposé à la CI. Audit/licence : les règles de la compétition interdisent la redistribution. |
| A11 | Source : **copie publique en dataset** (`dwiwahyuef/home-credit-indonesia-default-risk`), avec **vérification bloquante des tailles officielles** de chaque fichier | Compétition officielle | Choix de l'auteur : ne pas rejoindre la compétition. Tech : les 10 fichiers ont exactement les tailles officielles (`kaggle competitions files`), confirmées par une seconde copie indépendante. Audit : la taille identique ne prouve pas une identité bit à bit (pas de SHA-256 officiel publié). Le risque résiduel est accepté et documenté ; volumes et taux observés identiques aux chiffres publiés (307 511 lignes, 8,07 % de défauts). La licence d'usage des données reste celle de Home Credit, quelle que soit la source. |
| A10 | Hook pre-commit qui bloque `data/**.{csv,parquet,zip}`, `kaggle.json` et `access_token` | `.gitignore` seul | Un `git add -f` contourne `.gitignore`. Dans un contexte RGPD, une fuite de données individuelles dans l'historique git est difficile à purger. |

## 3. Contrôles qualité en place

| Contrôle | Niveau | Où |
|---|---|---|
| Colonne attendue absente, type modifié | Bloquant | `scoring.data.schema.validate_table` |
| Colonne inattendue | Avertissement | idem |
| Clé primaire nulle ou dupliquée (simple ou composite) | Bloquant | idem |
| `TARGET` non binaire ou manquante | Bloquant | idem |
| Archive téléchargée hors destination (zip slip) | Bloquant | `scoring.data.download.safe_extract` |
| Seuil de couverture de tests 85 % | Bloquant (CI) | `pyproject.toml` |

À ajouter en Phase 2 :
- cohérence temporelle (aucun fait réalisé après T0) ;
- sentinelles (`365243`, `XNA`) ;
- intégrité référentielle entre tables (`SK_ID_CURR`, `SK_ID_PREV`, `SK_ID_BUREAU`) ;
- bornes métier (montants ≥ 0, âge plausible).

## 4. Limites

- Le contrat de schéma est figé **à partir des données elles-mêmes** lors du premier `make data-schemas`. Il détecte les *changements*, pas une anomalie déjà présente au départ. La revue métier du premier snapshot est donc obligatoire.
- `make` n'est pas installé nativement sous Windows : il faut Git Bash + `winget install ezwinports.make`, ou bien lancer directement les commandes `uv run`.
- La CI tourne sous Linux uniquement : un problème de chemin propre à Windows ne serait détecté qu'en local.
- La clé de `installments_payments`, `credit_card_balance` et `POS_CASH_balance` n'est pas encore établie : l'unicité sera étudiée en Phase 2.
