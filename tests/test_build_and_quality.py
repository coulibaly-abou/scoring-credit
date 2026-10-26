"""Bout en bout sur des tables synthétiques minimales : qualité, construction, EDA."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from scoring.cli import main
from scoring.config import ROOT_ENV_VAR
from scoring.data.quality import run_quality_checks
from scoring.features.build import frame_fingerprint

TABLES = {
    "application_train": {
        "SK_ID_CURR": [1, 2, 3],
        "TARGET": [0, 1, 0],
        "CODE_GENDER": ["F", "M", "XNA"],
        "ORGANIZATION_TYPE": ["Business", "XNA", "Business"],
        "NAME_FAMILY_STATUS": ["Married", "Married", "Married"],
        "DAYS_EMPLOYED": [-100, 365243, -50],
        "DAYS_BIRTH": [-10000, -20000, -15000],
        "AMT_INCOME_TOTAL": [100.0, 200.0, 150.0],
        "AMT_CREDIT": [300.0, 400.0, 100.0],
        "AMT_ANNUITY": [30.0, 40.0, 10.0],
        "AMT_GOODS_PRICE": [300.0, 350.0, 100.0],
        "CNT_FAM_MEMBERS": [1.0, 2.0, 1.0],
    },
    "application_test": {
        "SK_ID_CURR": [4],
        "CODE_GENDER": ["F"],
        "ORGANIZATION_TYPE": ["Business"],
        "NAME_FAMILY_STATUS": ["Married"],
        "DAYS_EMPLOYED": [-10],
        "DAYS_BIRTH": [-9000],
        "AMT_INCOME_TOTAL": [100.0],
        "AMT_CREDIT": [100.0],
        "AMT_ANNUITY": [10.0],
        "AMT_GOODS_PRICE": [100.0],
        "CNT_FAM_MEMBERS": [1.0],
    },
    "bureau": {
        "SK_ID_CURR": [1, 4],
        "SK_ID_BUREAU": [10, 11],
        "CREDIT_ACTIVE": ["Active", "Closed"],
        "CREDIT_CURRENCY": ["currency 1", "currency 1"],
        "CREDIT_TYPE": ["Consumer credit", "Credit card"],
        "DAYS_CREDIT": [-10, -20],
        "DAYS_CREDIT_ENDDATE": [100.0, -5.0],
        "DAYS_ENDDATE_FACT": [None, -5.0],
        "DAYS_CREDIT_UPDATE": [5, -1],  # 5 : postérieur à T0
        "AMT_CREDIT_SUM": [100.0, 50.0],
        "AMT_CREDIT_SUM_DEBT": [50.0, 0.0],
        "AMT_CREDIT_SUM_OVERDUE": [0.0, 0.0],
        "CREDIT_DAY_OVERDUE": [0, 0],
        "CNT_CREDIT_PROLONG": [0, 0],
    },
    "bureau_balance": {
        "SK_ID_BUREAU": [10, 10, 99],
        "MONTHS_BALANCE": [0, -1, -1],
        "STATUS": ["1", "0", "0"],
    },
    "previous_application": {
        "SK_ID_CURR": [2],
        "SK_ID_PREV": [70],
        "NAME_CONTRACT_STATUS": ["Refused"],
        "DAYS_DECISION": [-30],
        "AMT_APPLICATION": [100.0],
        "AMT_CREDIT": [0.0],
        "CNT_PAYMENT": [None],
        "RATE_DOWN_PAYMENT": [None],
        "DAYS_FIRST_DRAWING": [365243.0],
        "DAYS_FIRST_DUE": [365243.0],
        "DAYS_LAST_DUE_1ST_VERSION": [365243.0],
        "DAYS_LAST_DUE": [365243.0],
        "DAYS_TERMINATION": [365243.0],
    },
    "installments_payments": {
        "SK_ID_CURR": [1],
        "SK_ID_PREV": [71],
        "NUM_INSTALMENT_VERSION": [1.0],
        "NUM_INSTALMENT_NUMBER": [1],
        "DAYS_INSTALMENT": [-40.0],
        "DAYS_ENTRY_PAYMENT": [-38.0],
        "AMT_INSTALMENT": [10.0],
        "AMT_PAYMENT": [10.0],
    },
    "pos_cash_balance": {
        "SK_ID_CURR": [1],
        "SK_ID_PREV": [71],
        "MONTHS_BALANCE": [-1],
        "SK_DPD_DEF": [0],
        "NAME_CONTRACT_STATUS": ["Active"],
        "CNT_INSTALMENT_FUTURE": [3.0],
    },
    "credit_card_balance": {
        "SK_ID_CURR": [1],
        "SK_ID_PREV": [72],
        "MONTHS_BALANCE": [-1],
        "AMT_BALANCE": [50.0],
        "AMT_CREDIT_LIMIT_ACTUAL": [100.0],
        "SK_DPD_DEF": [0],
        "AMT_DRAWINGS_ATM_CURRENT": [0.0],
        "AMT_PAYMENT_TOTAL_CURRENT": [10.0],
        "AMT_INST_MIN_REGULARITY": [10.0],
    },
    "columns_description": {"Row": ["SK_ID_CURR"], "Description": ["id"]},
}


@pytest.fixture
def interim_root(monkeypatch: pytest.MonkeyPatch, project_root: Path) -> Path:
    monkeypatch.setenv(ROOT_ENV_VAR, str(project_root))
    interim = project_root / "data" / "interim"
    interim.mkdir(parents=True)
    for name, data in TABLES.items():
        pl.DataFrame(data).write_parquet(interim / f"{name}.parquet")
    return project_root


def _lazy_tables() -> dict[str, pl.LazyFrame]:
    return {name: pl.LazyFrame(data) for name, data in TABLES.items()}


def test_quality_report() -> None:
    report = run_quality_checks(_lazy_tables())
    assert report["point_in_time_violations"]["bureau"]["DAYS_CREDIT_UPDATE"] == 1
    assert report["point_in_time_violations"]["bureau_balance"]["MONTHS_BALANCE"] == 1
    # Sentinelles comptées à part, jamais comme violations temporelles.
    assert sum(report["point_in_time_violations"].get("previous_application", {}).values()) == 0
    assert report["sentinels"]["previous_application"]["DAYS_TERMINATION"] == 1
    assert report["referential_integrity"]["bureau_balance.SK_ID_BUREAU -> bureau"]["orphans"] == 1
    assert report["application_train"]["unknown_categories"] == {
        "CODE_GENDER": 1,
        "ORGANIZATION_TYPE": 1,
    }


def test_build_eda_pipeline(interim_root: Path) -> None:
    assert main(["data", "quality"]) == 0
    assert json.loads((interim_root / "reports" / "quality_report.json").read_text("utf-8"))

    assert main(["data", "build"]) == 0
    train = pl.read_parquet(interim_root / "data" / "processed" / "features_train.parquet")
    test = pl.read_parquet(interim_root / "data" / "processed" / "features_test.parquet")

    assert train["SK_ID_CURR"].to_list() == [1, 2]  # demande XNA exclue
    assert train.height == train["SK_ID_CURR"].n_unique()  # jointures sans duplication
    by_id = {r["SK_ID_CURR"]: r for r in train.iter_rows(named=True)}
    assert by_id[1]["BUR_N_CREDITS"] == 1
    assert by_id[2]["BUR_N_CREDITS"] == 0  # sans historique : comptage à 0...
    assert by_id[2]["BUR_ACTIVE_SHARE"] is None  # ... mais ratio manquant
    assert by_id[1]["BUR_BB_DPD_SHARE"] == 0.0  # mois 0 (statut 1) exclu
    assert by_id[2]["PREV_N_REFUSED"] == 1
    assert by_id[2]["DAYS_EMPLOYED_ANOM"] == 1
    assert test["BUR_N_CREDITS"].to_list() == [1]
    assert "TARGET" not in test.columns

    dictionary = pl.read_csv(interim_root / "reports" / "feature_dictionary.csv")
    assert dictionary["feature"].is_unique().all()
    assert set(dictionary["feature"]) <= set(train.columns)

    assert main(["eda"]) == 0
    assert (interim_root / "reports" / "eda" / "univariate_numeric.csv").is_file()


def test_build_is_deterministic(interim_root: Path) -> None:
    processed = interim_root / "data" / "processed"
    runs = []
    for _ in range(2):
        assert main(["data", "build"]) == 0
        manifest = json.loads((processed / "features_manifest.json").read_text("utf-8"))
        runs.append(
            (manifest["train"]["sha256"], (processed / "features_train.parquet").read_bytes())
        )
    assert runs[0] == runs[1]


def test_fingerprint_detects_any_change() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    assert frame_fingerprint(df) == frame_fingerprint(df.clone())
    assert frame_fingerprint(df) != frame_fingerprint(
        df.with_columns(a=pl.Series([1.0, 2.0 + 1e-12]))
    )
    assert frame_fingerprint(df) != frame_fingerprint(df.reverse())
    assert frame_fingerprint(df) != frame_fingerprint(df.with_columns(pl.col("a").cast(pl.Float32)))
