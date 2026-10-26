from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from scoring.cli import main
from scoring.config import ROOT_ENV_VAR
from scoring.validation import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
    adversarial_oof,
    assign_splits,
    effective_sample_size,
    importance_weights,
    out_of_fold_predict,
    person_signature,
    summarize_splits,
    to_numeric_matrix,
)


def _population(n: int = 6000, seed: int = 0) -> pl.DataFrame:
    """Demandes synthétiques dont 20 % de personnes revenant une seconde fois."""
    rng = np.random.default_rng(seed)
    n_people = int(n / 1.2)
    birth = rng.integers(-25000, -7500, n_people)
    id_pub = birth + rng.integers(5000, 9000, n_people)
    reg = birth + rng.integers(1000, 15000, n_people)
    gender = rng.choice(["F", "M"], n_people)
    risky = rng.random(n_people) < 0.08
    person = np.r_[np.arange(n_people), rng.choice(n_people, n - n_people, replace=False)]
    shift = np.where(np.arange(n) < n_people, 0, rng.integers(100, 900, n))  # 2e demande plus tard
    return pl.DataFrame(
        {
            "SK_ID_CURR": rng.permutation(np.arange(100000, 100000 + n)),
            "CODE_GENDER": gender[person],
            "DAYS_BIRTH": birth[person] - shift,
            "DAYS_ID_PUBLISH": id_pub[person] - shift,
            "DAYS_REGISTRATION": (reg[person] - shift).astype(float),
            "TARGET": (risky[person] | (rng.random(n) < 0.02)).astype(int),
            "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        }
    )


@pytest.fixture(scope="module")
def population() -> pl.DataFrame:
    return _population()


@pytest.fixture(scope="module")
def splits(population: pl.DataFrame) -> pl.DataFrame:
    return assign_splits(population, ["TARGET", "NAME_CONTRACT_TYPE"], 5, 5, seed=42)


def test_signature_is_invariant_to_application_date() -> None:
    first = pl.DataFrame(
        {
            "CODE_GENDER": ["F"],
            "DAYS_BIRTH": [-15000],
            "DAYS_ID_PUBLISH": [-2000],
            "DAYS_REGISTRATION": [-5000.0],
        }
    )
    later = first.with_columns(pl.col(c) - 365 for c in first.columns if c != "CODE_GENDER")
    other = first.with_columns(DAYS_ID_PUBLISH=pl.lit(-2001))
    assert person_signature(first)[0] == person_signature(later)[0]
    assert person_signature(first)[0] != person_signature(other)[0]


def test_split_proportions_and_strata(population: pl.DataFrame, splits: pl.DataFrame) -> None:
    summary = {s["split"]: s for s in summarize_splits(population, splits)["splits"]}
    n = population.height
    assert summary[SPLIT_TEST]["n"] / n == pytest.approx(0.2, abs=0.02)
    assert summary[SPLIT_VALIDATION]["n"] / n == pytest.approx(0.2, abs=0.02)
    assert summary[SPLIT_TRAIN]["n"] / n == pytest.approx(0.6, abs=0.02)
    rate = population["TARGET"].mean()
    for s in summary.values():
        assert s["bad_rate"] == pytest.approx(rate, abs=0.01)


def test_no_person_spans_two_blocks(population: pl.DataFrame, splits: pl.DataFrame) -> None:
    summary = summarize_splits(population, splits)
    assert summary["multi_application_rows"] > 0  # le test a bien des personnes répétées
    assert summary["groups_spanning_splits"] == 0
    assert summary["groups_spanning_cv_folds"] == 0


def test_cv_folds_only_on_train(splits: pl.DataFrame) -> None:
    train = splits.filter(pl.col("split") == SPLIT_TRAIN)
    assert train["cv_fold"].null_count() == 0
    assert sorted(train["cv_fold"].unique().to_list()) == [0, 1, 2, 3, 4]
    assert splits.filter(pl.col("split") != SPLIT_TRAIN)["cv_fold"].null_count() == (
        splits.height - train.height
    )


def test_split_is_deterministic_and_order_independent(population: pl.DataFrame) -> None:
    args = (["TARGET", "NAME_CONTRACT_TYPE"], 5, 5)
    a = assign_splits(population, *args, seed=42)
    b = assign_splits(population.reverse(), *args, seed=42)
    c = assign_splits(population, *args, seed=7)
    assert a.equals(b)
    assert not a.equals(c)


def test_selection_outside_cv_fabricates_performance() -> None:
    # Bruit pur : 2000 variables, cible aléatoire. Sélectionner les 20 « meilleures »
    # variables sur tout l'échantillon avant la CV fabrique une AUC élevée.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2000))
    y = rng.integers(0, 2, 300)
    folds = np.arange(300) % 5

    selected = SelectKBest(f_classif, k=20).fit(X, y).transform(X)
    contaminated = out_of_fold_predict(LogisticRegression(max_iter=1000), selected, y, folds)
    clean = out_of_fold_predict(
        make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)),
        X,
        y,
        folds,
    )
    assert roc_auc_score(y, contaminated) > 0.75
    assert abs(roc_auc_score(y, clean) - 0.5) < 0.1


def test_numeric_matrix_codes_are_shared() -> None:
    both = pl.DataFrame({"cat": ["b", "a", "b", "c"], "x": [1, 2, 3, 4]})
    m = to_numeric_matrix(both, ["cat", "x"])
    assert m[0, 0] == m[2, 0]
    assert m[1, 0] < m[0, 0] < m[3, 0]


def test_adversarial_detects_shift_only_when_present() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(2000, 3))
    same = rng.normal(size=(2000, 3))
    shifted = rng.normal(loc=[1.5, 0, 0], size=(2000, 3))
    model = HistGradientBoostingClassifier(max_iter=50, random_state=0)
    y = np.r_[np.zeros(2000), np.ones(2000)]
    assert roc_auc_score(y, adversarial_oof(model, ref, same, 3, 0)) < 0.55
    assert roc_auc_score(y, adversarial_oof(model, ref, shifted, 3, 0)) > 0.8


def test_importance_weights_and_ess() -> None:
    assert effective_sample_size(np.ones(100)) == pytest.approx(100)
    assert effective_sample_size(np.r_[np.ones(99), 1000.0]) < 5
    w = importance_weights(np.array([0.5, 0.5, 0.999999]), clip_quantile=0.5)
    assert w.max() == pytest.approx(1.0)


def test_cli_split_and_shift(
    monkeypatch: pytest.MonkeyPatch, project_root: Path, population: pl.DataFrame
) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(project_root))
    processed = project_root / "data" / "processed"
    processed.mkdir(parents=True)
    population.write_parquet(processed / "features_train.parquet")
    population.drop("TARGET").head(1000).write_parquet(processed / "features_test.parquet")

    assert main(["split"]) == 0
    summary = json.loads((project_root / "reports" / "splits_summary.json").read_text("utf-8"))
    assert summary["groups_spanning_splits"] == 0
    assert len(summary["fingerprint"]) == 64
    assert pl.read_parquet(processed / "splits.parquet").height == population.height

    assert main(["shift"]) == 0
    shift = json.loads((project_root / "reports" / "population_shift.json").read_text("utf-8"))
    assert 0.0 <= shift["all_features"]["adversarial_auc"] <= 1.0
