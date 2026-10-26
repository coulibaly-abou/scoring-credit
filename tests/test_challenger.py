from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import spearmanr

from scoring.config import ChallengerConfig, ScalingConfig
from scoring.models.calibration import PlattCalibrator
from scoring.models.challenger import (
    ChallengerModel,
    base_params,
    build_fold_datasets,
    categories_of,
    cross_validate,
    feature_importance,
    fit_final,
    monotone_constraints,
    tune,
)
from scoring.models.metrics import bootstrap_gini, score_psi

CFG = ChallengerConfig(
    learning_rate=0.1,
    max_rounds=200,
    early_stopping_rounds=20,
    n_trials=2,
    rounds_multiplier=1.25,
    search_space={"num_leaves": [4, 16], "min_child_samples": [20, 200], "lambda_l2": [0.01, 1.0]},
)
SCALING = ScalingConfig(base_score=600, base_odds=50, pdo=20)


@pytest.fixture(scope="module")
def data() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    n = 6000
    risk = rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], n)
    logit = -2.5 + 1.0 * risk + np.where(cat == "c", 0.7, 0.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pl.DataFrame(
        {"risk": risk, "noise": rng.normal(size=n), "cat": cat, "TARGET": y}
    ).with_columns(pl.when(pl.col("risk") > 2.5).then(None).otherwise(pl.col("risk")).alias("risk"))


@pytest.fixture(scope="module")
def model(data: pl.DataFrame) -> ChallengerModel:
    features = ["risk", "noise", "cat"]
    return ChallengerModel(features, categories_of(data, features), {}, SCALING)


def test_monotone_constraints_mapping() -> None:
    trends = {"up": "ascending", "down": "descending"}
    cons = monotone_constraints(
        ["up", "down", "free", "cat"], lambda f: trends.get(f, "auto"), {"cat"}
    )
    assert cons == [1, -1, 0, 0]


def test_unknown_category_becomes_missing(model: ChallengerModel, data: pl.DataFrame) -> None:
    unseen = data.head(3).with_columns(cat=pl.lit("zzz"))
    assert model.frame(unseen)["cat"].isna().all()
    assert list(model.frame(data.head(3))["cat"].cat.categories) == ["a", "b", "c"]


def test_cv_tuning_and_final_model(model: ChallengerModel, data: pl.DataFrame) -> None:
    folds_id = np.arange(data.height) % 3
    folds = build_fold_datasets(model, data, folds_id)
    fixed = base_params(CFG, [1, 0, 0], seed=0)
    auc, iterations = cross_validate(fixed, folds, CFG)
    assert auc > 0.65 and len(iterations) == 3

    study = tune(folds, fixed, CFG, seed=0, n_trials=2)
    assert len(study.trials) == 2

    fit_final(model, data, {**fixed, **study.best_params}, num_rounds=50)
    margin = model.margin(data)
    # Contrainte monotone : la marge ne décroît jamais quand `risk` augmente (le reste fixé).
    grid = (
        data.head(1)
        .select("noise", "cat")
        .join(pl.DataFrame({"risk": np.linspace(-3, 2.4, 50)}), how="cross")
        .select(model.features)
    )
    assert np.all(np.diff(model.margin(grid)) >= -1e-12)

    model.calibrator = PlattCalibrator().fit(-margin, data["TARGET"].to_numpy())
    pd_hat = model.predict_pd(data)
    assert pd_hat.min() > 0 and pd_hat.max() < 1
    score = model.score(data)
    # Score élevé = PD faible : relation monotone (rangs), non linéaire (log-cote).
    assert spearmanr(score, pd_hat).statistic < -0.99
    assert feature_importance(model).iloc[0]["feature"] == "risk"


def test_deterministic_training(model: ChallengerModel, data: pl.DataFrame) -> None:
    fixed = {**base_params(CFG, [1, 0, 0], seed=0), "num_leaves": 8, "feature_fraction": 0.7}
    m1 = fit_final(ChallengerModel(model.features, model.categories, {}, SCALING), data, fixed, 30)
    m2 = fit_final(ChallengerModel(model.features, model.categories, {}, SCALING), data, fixed, 30)
    assert np.array_equal(m1.margin(data), m2.margin(data))


def test_paired_bootstrap_detects_better_model() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    good = y + rng.normal(0, 0.8, 3000)
    weak = y + rng.normal(0, 2.0, 3000)
    diff = bootstrap_gini(y, good, n_boot=200, pd_other=weak)
    assert diff["ci_low"] > 0 and diff["p_value_le_0"] == 0.0
    same = bootstrap_gini(y, good, n_boot=200, pd_other=good)
    assert same["estimate"] == 0.0


def test_score_psi() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(600, 40, 10000)
    assert score_psi(ref, rng.normal(600, 40, 10000)) < 0.01
    assert score_psi(ref, rng.normal(640, 40, 10000)) > 0.25
