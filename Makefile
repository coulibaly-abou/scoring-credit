# Point d'entrée unique des tâches du projet. Sous Windows : exécuter depuis Git Bash.
UV ?= uv
RUN := $(UV) run
export PYTHONHASHSEED := 0
export PYTHONIOENCODING := utf-8

.DEFAULT_GOAL := help
.PHONY: help install lint format typecheck test test-all ci \
        data data-download data-convert data-schemas data-validate data-quality \
        features eda split shift mlflow-ui clean

help: ## Liste les cibles disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install: ## Crée l'environnement (Python 3.11 + dépendances verrouillées) et les hooks git
	$(UV) sync --locked --all-groups
	$(RUN) pre-commit install

lint: ## Ruff + vérification du formatage black
	$(RUN) ruff check src tests
	$(RUN) black --check src tests

format: ## Corrige automatiquement lint et formatage
	$(RUN) ruff check --fix src tests
	$(RUN) black src tests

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

mlflow-ui: ## Interface MLflow sur http://127.0.0.1:5000
	$(RUN) mlflow ui --backend-store-uri sqlite:///mlruns.db

clean: ## Supprime caches et artefacts régénérables (jamais data/raw)
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
