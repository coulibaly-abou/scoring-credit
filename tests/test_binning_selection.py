from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scoring.config import BinningParams, SelectionParams, load_config
from scoring.features.binning import (
    VariableSpec,
    binning_table,
    fit_variable,
    information_value,
    observed_trend,
    psi,
    to_array,
    woe,
)
from scoring.features.select import run_selection
from scoring.features.selection import (
    FoldData,
    forward_stepwise,
    prune_correlated,
    univariate_filter,
    variance_inflation,
)
from scoring.validation import assign_splits

PARAMS = BinningParams(
    min_bin_size=0.05,
    max_n_bins=8,
    max_n_prebins=20,
    cat_cutoff=0.01,
    default_trend="auto_asc_desc",
)
SELECTION = SelectionParams(
    iv_min=0.02,
    iv_suspect=0.5,
    iv_fold_cv_max=0.25,
    psi_new_population_max=0.25,
    corr_max=0.7,
    vif_max=5.0,
    max_features=10,
    min_auc_gain=0.0005,
)


def _logistic_target(score: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(len(score)) < 1 / (1 + np.exp(-(score - 2.5)))).astype(int)


def test_psi() -> None:
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 5, 10000)
    assert psi(ref, rng.integers(0, 5, 10000)) < 0.01
    assert psi(ref, rng.choice(5, 10000, p=[0.6, 0.1, 0.1, 0.1, 0.1])) > 0.25


def test_monotonic_binning_with_missing_class() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    y = _logistic_target(x, rng)
    x[:2000] = np.nan  # manquants : classe à part
    optb = fit_variable(VariableSpec("x", "numerical", "ascending"), x, y, PARAMS)

    table = binning_table(optb)
    assert optb.status == "OPTIMAL"
    assert observed_trend(optb) == "ascending"
    assert "Missing" in table["Bin"].astype(str).tolist()
    assert (table.loc[table["Count"] > 0, "Count (%)"].iloc[:-2] >= 0.05 - 1e-9).all()
    assert information_value(optb) > 0.1
    assert np.isfinite(woe(optb, x)).all()


def test_categorical_rare_modalities_and_nulls() -> None:
    rng = np.random.default_rng(0)
    cats = rng.choice(["A", "B", "C", "rare"], 20000, p=[0.5, 0.3, 0.195, 0.005])
    risk = {"A": 0.0, "B": 1.0, "C": 2.0, "rare": 3.0}
    y = _logistic_target(np.vectorize(risk.get)(cats) + 1.5, rng)
    series = pl.Series(cats.tolist()).set(pl.Series(np.arange(20000) < 500), None)
    optb = fit_variable(VariableSpec("c", "categorical", "none"), to_array(series), y, PARAMS)
    assert optb.status == "OPTIMAL"
    assert np.isfinite(woe(optb, to_array(series))).all()


def test_univariate_filter_reasons() -> None:
    report = pl.DataFrame(
        {
            "feature": ["ok", "weak", "leak", "unstable", "drift", "solver"],
            "status": ["OPTIMAL"] * 5 + ["INFEASIBLE"],
            "iv": [0.1, 0.01, 0.9, 0.1, 0.1, 0.1],
            "iv_fold_cv": [0.05, 0.05, 0.05, 0.6, 0.05, 0.05],
            "psi_new_population": [0.01, 0.01, 0.01, 0.01, 0.4, 0.01],
            "min_bin_share": [0.05] * 6,
        }
    )
    reasons = dict(
        univariate_filter(report, SELECTION, 0.05).select("feature", "reason").iter_rows()
    )
    assert reasons == {
        "ok": None,
        "weak": "iv_too_low",
        "leak": "iv_suspect_leakage",
        "unstable": "iv_unstable_across_folds",
        "drift": "unstable_on_new_population",
        "solver": "binning_not_optimal",
    }


def test_prune_correlated_keeps_highest_iv() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=1000)
    woe_map = {"a": a, "a_bis": a + rng.normal(0, 0.1, 1000), "b": rng.normal(size=1000)}
    kept, dropped = prune_correlated(woe_map, {"a": 0.3, "a_bis": 0.2, "b": 0.1}, 0.7)
    assert kept == ["a", "b"]
    assert dropped["a_bis"].startswith("a ")


def test_variance_inflation() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 3))
    assert variance_inflation(X).max() < 1.1
    collinear = np.column_stack([X, X[:, 0] + X[:, 1] + rng.normal(0, 0.05, 5000)])
    assert variance_inflation(collinear).max() > 50


def test_forward_stepwise_picks_signal_and_stops() -> None:
    rng = np.random.default_rng(0)
    n = 8000
    s1, s2, noise = rng.normal(size=(3, n))
    y = _logistic_target(1.2 * s1 + 0.6 * s2 + 1.5, rng)
    X = np.column_stack([s1, s2, noise, s1 + rng.normal(0, 0.01, n)])  # 4e : quasi-doublon
    folds = []
    fold_id = np.arange(n) % 3
    for k in range(3):
        v = fold_id == k
        folds.append(FoldData(X[~v], y[~v], X[v], y[v]))
    result = forward_stepwise(folds, ["s1", "s2", "noise", "s1_dup"], X, SELECTION, n_jobs=1)
    assert result.selected[:2] in (["s1", "s2"], ["s1_dup", "s2"])
    assert "noise" not in result.selected
    assert not {"s1", "s1_dup"} <= set(result.selected)  # VIF : jamais les deux
    gains = [s["gain"] for s in result.steps]
    assert all(g >= SELECTION.min_auc_gain for g in gains)


def test_feature_config_rules(cfg) -> None:
    fc = cfg.features
    assert fc.exclusion_reason("CODE_GENDER") == "protected_attribute"
    assert fc.exclusion_reason("BUR_BB_DPD_SHARE") == "collection_artefact"
    assert fc.exclusion_reason("APARTMENTS_MODE") == "redundant_family"
    assert fc.exclusion_reason("APARTMENTS_AVG") is None
    assert fc.trend_for("EXT_SOURCE_3") == "descending"
    assert fc.trend_for("INST_LATE_SHARE") == "ascending"
    assert fc.trend_for("AMT_CREDIT") == "auto_asc_desc"


def test_run_selection_end_to_end(project_root: Path) -> None:
    rng = np.random.default_rng(0)
    n = 6000
    signal = rng.normal(size=n)
    y = _logistic_target(0.7 * signal + 0.5, rng)
    df = pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(n),
            "TARGET": y,
            "CODE_GENDER": rng.choice(["F", "M"], n),
            "DAYS_BIRTH": rng.integers(-25000, -7000, n),
            "DAYS_ID_PUBLISH": rng.integers(-5000, 0, n),
            "DAYS_REGISTRATION": rng.integers(-9000, 0, n).astype(float),
            "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
            "EXT_SOURCE_3": -signal + rng.normal(0, 0.8, n),
            "INST_LATE_SHARE": signal + rng.normal(0, 1.2, n),
            "noise": rng.normal(size=n),
        }
    )
    cfg = load_config(project_root)
    processed = cfg.paths.processed
    processed.mkdir(parents=True)
    df.write_parquet(processed / "features_train.parquet")
    df.drop("TARGET").write_parquet(processed / "features_test.parquet")
    assign_splits(df, ["TARGET"], 5, 5, seed=0).write_parquet(processed / "splits.parquet")

    summary = run_selection(cfg, n_jobs=1)

    assert set(summary["selected"]) <= {"EXT_SOURCE_3", "INST_LATE_SHARE"}
    assert "EXT_SOURCE_3" in summary["selected"]
    variables = pl.read_csv(cfg.paths.reports / "selection" / "variables.csv")
    reasons = dict(variables.select("feature", "reason").iter_rows())
    assert reasons["CODE_GENDER"] == "protected_attribute"
    assert reasons["noise"] == "iv_too_low"
    assert reasons["EXT_SOURCE_3"] is None
    assert variables.height == df.width - 2  # une ligne par colonne hors clé et cible
    assert json.loads((cfg.paths.reports / "selection" / "summary.json").read_text("utf-8"))
    assert (cfg.root / "artifacts" / "selection_binning.joblib").is_file()

    variant = run_selection(
        cfg, n_jobs=1, variant="no_ext", extra_exclude={"EXT_SOURCE_3": "variant"}
    )
    assert "EXT_SOURCE_3" not in variant["selected"]
    assert (cfg.paths.reports / "no_ext" / "variables.csv").is_file()


@pytest.mark.parametrize("trend", ["ascending", "descending"])
def test_imposed_trend_is_respected_even_against_noise(trend: str) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=5000)
    y = (rng.random(5000) < 0.08).astype(int)  # aucune relation
    optb = fit_variable(VariableSpec("x", "numerical", trend), x, y, PARAMS)
    assert observed_trend(optb) in (trend, "flat")


def test_tiny_bin_is_rejected() -> None:
    report = pl.DataFrame(
        {
            "feature": ["tiny", "ok"],
            "status": ["OPTIMAL", "OPTIMAL"],
            "iv": [0.1, 0.1],
            "iv_fold_cv": [0.05, 0.05],
            "psi_new_population": [0.01, 0.01],
            "min_bin_share": [0.0005, 0.0499999],
        }
    )
    reasons = dict(
        univariate_filter(report, SELECTION, 0.05).select("feature", "reason").iter_rows()
    )
    assert reasons == {"tiny": "bin_below_min_size", "ok": None}


def test_category_merges_and_categorical_trend() -> None:
    from scoring.features.binning import apply_category_merges, min_regular_bin_share

    df = pl.DataFrame({"EDU": ["Academic degree", "Higher education", None], "x": [1, 2, 3]})
    merged = apply_category_merges(
        df, {"EDU": {"Academic degree": "Higher education"}, "ABSENT": {}}
    )
    assert merged["EDU"].to_list() == ["Higher education", "Higher education", None]

    rng = np.random.default_rng(0)
    cats = rng.choice(["A", "B", "C"], 5000)
    y = (rng.random(5000) < np.where(cats == "A", 0.2, 0.05)).astype(int)
    optb = fit_variable(VariableSpec("c", "categorical", "none"), cats.astype(object), y, PARAMS)
    assert observed_trend(optb) == "n/a"
    assert min_regular_bin_share(optb) > 0.2
