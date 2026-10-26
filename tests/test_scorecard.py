from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from scoring.config import BinningParams, ScalingConfig
from scoring.features.binning import VariableSpec, fit_variable, to_array
from scoring.models.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    align_to_central_tendency,
    compare_calibrators,
)
from scoring.models.metrics import all_metrics, ks_statistic
from scoring.models.scorecard import ScorecardModel

PARAMS = BinningParams(
    min_bin_size=0.05,
    max_n_bins=6,
    max_n_prebins=20,
    cat_cutoff=0.01,
    default_trend="auto_asc_desc",
)
SCALING = ScalingConfig(base_score=600, base_odds=50, pdo=20)


@pytest.fixture(scope="module")
def data() -> tuple[pl.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 20000
    a, b = rng.normal(size=(2, n))
    cat = rng.choice(["low", "mid", "high"], n)
    logit = -2.5 + 0.8 * a - 0.5 * b + np.select([cat == "high", cat == "mid"], [0.6, 0.2], 0.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pl.DataFrame({"a": a, "b": b, "cat": cat}), y


@pytest.fixture(scope="module")
def model(data: tuple[pl.DataFrame, np.ndarray]) -> ScorecardModel:
    df, y = data
    specs = [
        VariableSpec("a", "numerical", "ascending"),
        VariableSpec("b", "numerical", "descending"),
        VariableSpec("cat", "categorical", "none"),
    ]
    binnings = {s.name: fit_variable(s, to_array(df[s.name]), y, PARAMS) for s in specs}
    m = ScorecardModel(["a", "b", "cat"], binnings, {}, SCALING).fit(df, y)
    return m.calibrate(df, y, "platt")


def test_coefficients_have_woe_sign_and_inference(model: ScorecardModel) -> None:
    assert all(c < 0 for c in model.coefficients.values())
    assert model.inference is not None
    assert (model.inference.loc[1:, "p_value"] < 0.05).all()


def test_score_is_sum_of_integer_points(model: ScorecardModel, data) -> None:
    df, _ = data
    points = model.points_matrix(df.head(50))
    assert np.allclose(points, np.round(points))
    assert np.array_equal(model.score(df.head(50)), points.sum(axis=1))


def test_scaling_anchor(model: ScorecardModel) -> None:
    # À log-cote ln(50), le score vaut 600 ; +20 points doublent la cote.
    assert model.offset + model.factor * np.log(50) == pytest.approx(600)
    assert model.factor * np.log(2) == pytest.approx(20)


def test_pd_decreases_with_score_and_matches_rate(model: ScorecardModel, data) -> None:
    df, y = data
    score, pd_hat = model.score(df), model.predict_pd(df)
    order = np.argsort(score)
    assert np.all(np.diff(pd_hat[order]) <= 1e-12)
    assert pd_hat.mean() == pytest.approx(y.mean(), rel=0.02)
    assert all_metrics(y, pd_hat)["gini"] > 0.3


def test_scorecard_table_reproduces_points(model: ScorecardModel) -> None:
    table = model.scorecard_table()
    assert set(table["feature"]) == {"a", "b", "cat"}
    assert np.allclose(table["points"], np.round(table["points"]))
    # Le meilleur attribut d'une variable de risque croissant a plus de points.
    a = table[(table["feature"] == "a") & ~table["bin"].isin(["Special", "Missing"])]
    assert a["points"].iloc[0] > a["points"].iloc[-1]


def test_uncalibrated_model_refuses_pd(data) -> None:
    df, _ = data
    m = ScorecardModel(["a"], {}, {}, SCALING)
    with pytest.raises(RuntimeError, match="non calibrée"):
        m.predict_pd(df)


def test_calibrators_and_comparison() -> None:
    rng = np.random.default_rng(0)
    score = rng.normal(550, 40, 5000)
    true_pd = 1 / (1 + np.exp(-(-2.5 - (score - 550) / 30)))
    y = (rng.random(5000) < true_pd).astype(int)
    platt = PlattCalibrator().fit(score, y)
    iso = IsotonicCalibrator().fit(score, y)
    assert platt.b < 0
    assert np.all(np.diff(iso.predict(np.sort(score))) <= 1e-12)
    losses = compare_calibrators(score, y, ["platt", "isotonic"], 5, seed=0)
    assert losses["platt"] <= losses["isotonic"] + 0.005  # vraie forme logistique


def test_central_tendency_alignment_preserves_order() -> None:
    pd_hat = np.array([0.01, 0.05, 0.10, 0.30])
    aligned, delta = align_to_central_tendency(pd_hat, 0.15)
    assert aligned.mean() == pytest.approx(0.15)
    assert delta > 0
    assert np.array_equal(np.argsort(aligned), np.argsort(pd_hat))


def test_ks() -> None:
    y = np.array([0, 0, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert ks_statistic(y, np.array([0.5, 0.5, 0.5, 0.5])) <= 1.0
