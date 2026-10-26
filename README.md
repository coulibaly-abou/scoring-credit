# Scoring PD d'octroi — crédit à la consommation

Modèle de probabilité de défaut à l'octroi (scorecard champion, LightGBM challenger), stratégie de cut-off optimisée sur le profit, API de scoring et monitoring. Données : [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk).

> README provisoire (Phase 1). La version complète (architecture, résultats) sera écrite en Phase 12.
> Cadrage et décisions validées : [docs/00_cadrage.md](docs/00_cadrage.md). Choix techniques : [docs/01_architecture.md](docs/01_architecture.md).

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/), git, et `make` (sous Windows : Git Bash + `winget install ezwinports.make`).

```bash
make install        # Python 3.11 + dépendances verrouillées (uv.lock) + hooks pre-commit
make ci             # lint, typage, tests : doit passer avant tout commit
```

Sans `make`, chaque cible correspond à une commande `uv run ...` visible dans le [Makefile](Makefile).

## Données

Les données ne sont pas versionnées (licence Kaggle, ~2,7 Go décompressées).

1. **Source** : par défaut, une copie publique en dataset, dont les tailles de fichiers sont vérifiées contre la source officielle (voir `kaggle:` dans [configs/base.yaml](configs/base.yaml) et la décision A11). Pour utiliser la compétition officielle, mettre `source: competition` et `ref: home-credit-default-risk`, après avoir accepté ses règles sur kaggle.com (sinon `403`).
2. **S'authentifier** (client `kaggle` ≥ 2, une seule méthode suffit) :
   - **OAuth (recommandé, aucun secret à manipuler)** : `uv run kaggle auth login`, puis valider dans le navigateur.
   - **Jeton d'API** : *kaggle.com → Settings → API → Generate New Token*, puis au choix :
     - le copier dans `~/.kaggle/access_token` (Windows : `C:\Users\<vous>\.kaggle\access_token`) ;
     - ou l'exporter dans la variable `KAGGLE_API_TOKEN`.

   Le jeton reste hors du dépôt : un hook pre-commit bloque `access_token` et `kaggle.json`.
3. **Télécharger, convertir, contrôler** :

```bash
make data-download   # ~720 Mo zip -> data/raw/*.csv, tailles vérifiées, MANIFEST.json (SHA-256)
make data-convert    # data/raw/*.csv -> data/interim/<table>.parquet (zstd, lecture en flux)
make data-schemas    # première fois uniquement : fige configs/schemas/*.yaml, à committer
make data-validate   # schéma, unicité des clés, cible binaire ; code retour ≠ 0 si écart
```

| Table | Rôle |
|---|---|
| `application_train` / `application_test` | Demande courante (une ligne = un `SK_ID_CURR`) ; seul `train` porte `TARGET` |
| `bureau`, `bureau_balance` | Crédits déclarés dans d'autres établissements et leur historique mensuel |
| `previous_application` | Demandes antérieures chez Home Credit (accordées et refusées) |
| `installments_payments`, `POS_CASH_balance`, `credit_card_balance` | Historique de remboursement des crédits antérieurs |

## Structure

```
configs/            base.yaml (chemins, MLflow, contrats de tables), economics.yaml (LGD, marge, D9)
configs/schemas/    contrats de schéma figés et versionnés
src/scoring/        package : config, reproductibilité, logging, tracking MLflow, data/, features/, eda
tests/              pytest, uniquement sur données synthétiques (CI sans données réelles)
notebooks/          exploration uniquement (voir notebooks/README.md)
docs/               cadrage, architecture, data & EDA, puis dossier de modélisation
reports/            sorties agrégées versionnées : qualité, EDA, dictionnaire des variables
data/{raw,interim,processed}/   non versionné
```
