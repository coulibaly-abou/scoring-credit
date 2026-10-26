from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from scoring.eda import (
    LEAKAGE_AUC_THRESHOLD,
    categorical_profile,
    target_summary,
    univariate_numeric,
)


@pytest.fixture
def df() -> pl.DataFrame:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    return pl.DataFrame(
        {
            "SK_ID_CURR": np.arange(2000),
            "TARGET": y,
            "leaky": y + rng.normal(0, 0.1, 2000),  # quasi la cible
            "protective": -y + rng.normal(0, 2, 2000),
            "noise": rng.normal(0, 1, 2000),
            "with_missing": np.where(y == 1, np.nan, 1.0),
            "segment": np.where(y == 1, "A", "B"),
        }
    )


def test_target_summary() -> None:
    summary = target_summary(pl.DataFrame({"TARGET": [0, 0, 0, 1]}))
    assert summary == {"n": 4, "n_bad": 1, "bad_rate": 0.25, "good_bad_ratio": 3.0}


def test_univariate_flags_leakage_and_direction(df: pl.DataFrame) -> None:
    out = {r["feature"]: r for r in univariate_numeric(df).iter_rows(named=True)}
    assert "SK_ID_CURR" not in out and "TARGET" not in out
    assert out["leaky"]["auc"] > LEAKAGE_AUC_THRESHOLD and out["leaky"]["leakage_flag"]
    assert out["protective"]["direction"] == -1
    assert abs(out["noise"]["auc"] - 0.5) < 0.05 and not out["noise"]["leakage_flag"]


def test_univariate_informative_missing(df: pl.DataFrame) -> None:
    row = univariate_numeric(df).filter(pl.col("feature") == "with_missing").row(0, named=True)
    # Manquant = défaut, donc la variable constante sur les présents n'a pas d'AUC.
    assert row["bad_rate_missing"] == 1.0
    assert row["bad_rate_present"] == 0.0
    assert row["auc"] is None or np.isnan(row["auc"])


def test_categorical_profile() -> None:
    data = pl.DataFrame(
        {"TARGET": [1, 0, 0, 0] + [0] * 196, "segment": ["A", "A", None, "B"] + ["B"] * 196}
    )
    out = categorical_profile(data)
    rows = {r["modality"]: r for r in out.iter_rows(named=True)}
    assert rows["A"]["bad_rate"] == 0.5
    assert rows["<manquant>"]["rare"]
    assert not rows["B"]["rare"]
