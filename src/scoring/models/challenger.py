"""Challenger LightGBM sous contraintes monotones, optimisé par Optuna.

Choix de conception :

- **mêmes données que le champion** : mêmes exclusions a priori, mêmes plis de CV
  par groupe-personne. Seule la méthode change, ce qui rend la comparaison honnête ;
- **contraintes monotones** reprises des sens métier de la Phase 4 : le gradient
  boosting reste libre sur les interactions, mais pas sur le sens d'une variable
  (un retard plus long ne peut pas faire baisser la PD) ;
- **pas de rééquilibrage des classes** : la PD doit rester calibrée sur le vrai taux
  de défaut (Phase 2, §4.1) ;
- **nombre d'arbres issu de la CV** (moyenne des meilleures itérations), et non d'un
  early stopping sur le bloc validation, qui reste réservé à la calibration et à la
  comparaison ;
- **déterminisme** : ``deterministic=True``, graines fixées, ``force_row_wise``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from scoring.config import ChallengerConfig, ScalingConfig
from scoring.features.binning import apply_category_merges
from scoring.models.calibration import IsotonicCalibrator, PlattCalibrator

logger = logging.getLogger(__name__)

TREND_TO_CONSTRAINT = {"ascending": 1, "descending": -1}


@dataclass
class ChallengerModel:
    """Booster LightGBM, encodage des catégories et calibration."""

    features: list[str]
    categories: dict[str, list[str]]
    category_merges: dict[str, dict[str, str]]
    scaling: ScalingConfig
    params: dict[str, Any] = field(default_factory=dict)
    booster: lgb.Booster | None = None
    calibrator: PlattCalibrator | IsotonicCalibrator | None = None
    calibration_method: str | None = None

    def frame(self, df: pl.DataFrame) -> pd.DataFrame:
        """Table pandas avec catégories figées sur le train.

        Une modalité inconnue devient un manquant (et non un nouveau code), si
        bien qu'un jeu de catégories différent en production ne décale pas l'encodage.
        """
        prepared = apply_category_merges(df, self.category_merges).select(self.features)
        out = prepared.to_pandas()
        for col, cats in self.categories.items():
            out[col] = pd.Categorical(out[col], categories=cats)
        return out

    def margin(self, df: pl.DataFrame) -> np.ndarray:
        """Log-cote brute du booster (croissante avec le risque)."""
        assert self.booster is not None
        return np.asarray(self.booster.predict(self.frame(df), raw_score=True))

    def predict_pd(self, df: pl.DataFrame) -> np.ndarray:
        """PD calibrée (le calibrateur prend un score croissant avec la qualité)."""
        if self.calibrator is None:
            raise RuntimeError("Challenger non calibré.")
        return np.asarray(self.calibrator.predict(-self.margin(df)))

    def score(self, df: pl.DataFrame) -> np.ndarray:
        """Score à la même échelle que la scorecard (600 = 50:1, PDO 20)."""
        p = np.clip(self.predict_pd(df), 1e-9, 1 - 1e-9)
        factor = self.scaling.pdo / np.log(2)
        offset = self.scaling.base_score - factor * np.log(self.scaling.base_odds)
        return np.asarray(np.round(offset + factor * np.log((1 - p) / p)))


def categories_of(df: pl.DataFrame, features: list[str]) -> dict[str, list[str]]:
    """Modalités observées (triées) des variables texte."""
    return {
        f: sorted(df[f].drop_nulls().unique().to_list())
        for f in features
        if df.schema[f] == pl.String
    }


def monotone_constraints(features: list[str], trend_for: Any, categorical: set[str]) -> list[int]:
    """+1 si la PD doit croître avec la variable, -1 si elle doit décroître, 0 sinon."""
    return [0 if f in categorical else TREND_TO_CONSTRAINT.get(trend_for(f), 0) for f in features]


def base_params(cfg: ChallengerConfig, constraints: list[int], seed: int) -> dict[str, Any]:
    """Paramètres fixes (non optimisés)."""
    return {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": cfg.learning_rate,
        "monotone_constraints": constraints,
        "monotone_constraints_method": "intermediate",
        "bagging_freq": 1,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
    }


@dataclass
class FoldDatasets:
    """Datasets LightGBM d'un pli, construits une fois et réutilisés par tous les essais."""

    train: lgb.Dataset
    valid: lgb.Dataset
    y_valid: np.ndarray


def build_fold_datasets(
    model: ChallengerModel, train: pl.DataFrame, folds: np.ndarray
) -> list[FoldDatasets]:
    """Prépare les datasets des plis (``feature_pre_filter=False`` : ``min_child_samples`` varie)."""
    X = model.frame(train)
    y = train["TARGET"].to_numpy()
    out = []
    for k in np.unique(folds):
        valid = folds == k
        dtrain = lgb.Dataset(
            X[~valid], y[~valid], params={"feature_pre_filter": False}, free_raw_data=False
        )
        dvalid = lgb.Dataset(X[valid], y[valid], reference=dtrain, free_raw_data=False)
        out.append(FoldDatasets(dtrain, dvalid, y[valid]))
    return out


def cross_validate(
    params: dict[str, Any],
    folds: list[FoldDatasets],
    cfg: ChallengerConfig,
    trial: optuna.Trial | None = None,
) -> tuple[float, list[int]]:
    """AUC moyenne hors pli et meilleure itération de chaque pli (élagage Optuna après chaque pli)."""
    aucs, iterations = [], []
    for k, fold in enumerate(folds):
        booster = lgb.train(
            params,
            fold.train,
            num_boost_round=cfg.max_rounds,
            valid_sets=[fold.valid],
            callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
        )
        pred = booster.predict(fold.valid.get_data(), num_iteration=booster.best_iteration)
        aucs.append(float(roc_auc_score(fold.y_valid, pred)))
        iterations.append(int(booster.best_iteration))
        if trial is not None:
            trial.report(float(np.mean(aucs)), step=k)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(aucs)), iterations


def suggest_params(trial: optuna.Trial, space: dict[str, list[float]]) -> dict[str, Any]:
    """Échantillonne un jeu d'hyperparamètres dans l'espace de recherche."""
    log_scale = {"lambda_l1", "lambda_l2"}
    integer = {"num_leaves", "min_child_samples"}
    params: dict[str, Any] = {}
    for name, (low, high) in space.items():
        if name in integer:
            params[name] = trial.suggest_int(name, int(low), int(high), log=True)
        else:
            params[name] = trial.suggest_float(name, low, high, log=name in log_scale)
    return params


def tune(
    folds: list[FoldDatasets],
    fixed: dict[str, Any],
    cfg: ChallengerConfig,
    seed: int,
    n_trials: int,
) -> optuna.Study:
    """Optimisation bayésienne (TPE) de l'AUC en CV, avec élagage médian."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {**fixed, **suggest_params(trial, cfg.search_space)}
        auc, iterations = cross_validate(params, folds, cfg, trial)
        trial.set_user_attr("best_iterations", iterations)
        logger.info("Essai %d : AUC CV %.4f", trial.number, auc)
        return auc

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=n_trials)
    return study


def fit_final(
    model: ChallengerModel, train: pl.DataFrame, params: dict[str, Any], num_rounds: int
) -> ChallengerModel:
    """Ajuste le booster final sur tout le bloc train."""
    dtrain = lgb.Dataset(model.frame(train), train["TARGET"].to_numpy())
    model.params = {**params, "num_rounds": num_rounds}
    model.booster = lgb.train(params, dtrain, num_boost_round=num_rounds)
    return model


def feature_importance(model: ChallengerModel) -> pd.DataFrame:
    """Importance par gain (part du gain total), triée."""
    assert model.booster is not None
    gain = model.booster.feature_importance(importance_type="gain")
    out = pd.DataFrame({"feature": model.features, "gain": gain})
    out["gain_share"] = out["gain"] / out["gain"].sum()
    return out.sort_values("gain", ascending=False).reset_index(drop=True)
