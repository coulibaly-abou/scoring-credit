# Point d'entrée unique des tâches du projet. Sous Windows : exécuter depuis Git Bash.
UV ?= uv
RUN := $(UV) run
export PYTHONHASHSEED := 0
export PYTHONIOENCODING := utf-8

.DEFAULT_GOAL := help
.PHONY: help install lint format typecheck test test-all ci \
        data data-download data-convert data-schemas data-validate data-quality \
        features eda split shift select scorecard challenger evaluate decide audit \
        bundle monitor evidently notebook api app models mlflow-ui clean

help: ## Liste les cibles disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install: ## Crée l'environnement (Python 3.11 + dépendances verrouillées) et les hooks git
	$(UV) sync --locked --all-groups
	$(RUN) pre-commit install

lint: ## Ruff + vérification du formatage black
	$(RUN) ruff check src tests app
	$(RUN) black --check src tests app

format: ## Corrige automatiquement lint et formatage
	$(RUN) ruff check --fix src tests app
	$(RUN) black src tests app

typecheck: ## mypy strict sur le package
	$(RUN) mypy src

test: ## Tests unitaires (sans données réelles), comme en CI
	$(RUN) pytest -m "not data"

test-all: ## Tous les tests, y compris ceux sur données Kaggle réelles
	$(RUN) pytest

ci: lint typecheck test ## Reproduit la CI en local

data: data-download data-convert data-validate data-quality features ## Chaîne données complète

data-download: ## Télécharge Home Credit et écrit data/raw/MANIFEST.json
	$(RUN) scoring data download

data-convert: ## CSV bruts -> data/interim/*.parquet
	$(RUN) scoring data convert

data-schemas: ## Fige les contrats de schéma (une seule fois, puis commit)
	$(RUN) scoring data snapshot-schemas

data-validate: ## Valide les Parquet contre leurs contrats
	$(RUN) scoring data validate

data-quality: ## Rapport qualité des tables brutes -> reports/quality_report.json
	$(RUN) scoring data quality

features: ## Table de modélisation -> data/processed/features_{train,test}.parquet
	$(RUN) scoring data build

eda: ## Analyses univariées et bivariées -> reports/eda/
	$(RUN) scoring eda

split: ## Découpage train/validation/test par personne -> data/processed/splits.parquet
	$(RUN) scoring split

shift: ## Validation adversariale train vs application_test -> reports/population_shift.json
	$(RUN) scoring shift

select: ## Phase 4 : binning, WOE/IV, sélection (avec et sans scores externes)
	$(RUN) scoring select
	$(RUN) scoring select --without-ext-source

scorecard: ## Phase 5 : scorecard champion et modèle de repli
	$(RUN) scoring scorecard
	$(RUN) scoring scorecard --selection selection_no_ext

challenger: ## Phase 6 : LightGBM optimisé par Optuna (~40 min)
	$(RUN) scoring challenger

evaluate: ## Phase 7 : évaluation finale sur le bloc test
	$(RUN) scoring evaluate

decide: ## Phase 8 : cut-off, swap-set, reject inference
	$(RUN) scoring decide

audit: ## Phase 9 : motifs de refus, SHAP, équité
	$(RUN) scoring audit

bundle: ## Phase 10 : bundle de déploiement + Model Registry MLflow
	$(RUN) scoring bundle --register

monitor: ## Phase 11 : dérive et backtesting simulés
	$(RUN) scoring monitor

evidently: ## Rapport de dérive Evidently (environnement isolé : Evidently 0.7 exige pandas < 3)
	$(UV) run --isolated --no-project --python 3.11 --with "evidently==0.7.23" --with "pandas<3" --with pyarrow python scripts/evidently_report.py

notebook: ## Notebook de présentation des résultats (généré et exécuté)
	$(RUN) python scripts/build_presentation_notebook.py

models: select scorecard challenger evaluate decide audit bundle monitor ## Phases 4 à 11

api: ## API de scoring sur http://127.0.0.1:8000/docs (exige SCORING_API_KEY)
	$(RUN) uvicorn scoring.serving.api:app --port 8000

app: ## Démo métier Streamlit
	$(RUN) streamlit run app/streamlit_app.py

mlflow-ui: ## Interface MLflow sur http://127.0.0.1:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlruns.db

clean: ## Supprime caches et artefacts régénérables (jamais data/raw)
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
