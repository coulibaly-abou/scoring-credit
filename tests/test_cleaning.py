from __future__ import annotations

import polars as pl

from scoring.data.cleaning import (
    SENTINEL_DAYS,
    clean_application,
    clean_secondary,
    count_point_in_time_violations,
    enforce_point_in_time,
)


def test_clean_application(application_df: pl.DataFrame) -> None:
    raw = application_df.with_columns(
        CODE_GENDER=pl.Series(["F", "XNA", "M", "F"]),
        ORGANIZATION_TYPE=pl.Series(["Business", "XNA", "XNA", "Unknown"]),
    )
    out = clean_application(raw.lazy()).collect()

    assert out["SK_ID_CURR"].to_list() == [100001, 100003, 100004]  # XNA genre exclu (D4)
    assert out["DAYS_EMPLOYED"].to_list() == [-637, None, -3039]
    assert out["DAYS_EMPLOYED_ANOM"].to_list() == [0, 1, 0]
    assert out["ORGANIZATION_TYPE"].to_list() == ["Business", None, None]


def test_bureau_realised_dates_after_t0_are_nullified() -> None:
    bureau = pl.LazyFrame(
        {
            "DAYS_CREDIT": [-100, -50],
            "DAYS_ENDDATE_FACT": [-10.0, None],
            "DAYS_CREDIT_UPDATE": [-5, 372],
            "DAYS_CREDIT_ENDDATE": [200.0, 300.0],  # date prévue : autorisée
        }
    )
    out = enforce_point_in_time(bureau, "bureau").collect()
    assert out["DAYS_CREDIT_UPDATE"].to_list() == [-5, None]
    assert out["DAYS_CREDIT_ENDDATE"].to_list() == [200.0, 300.0]


def test_monthly_tables_drop_application_month() -> None:
    bb = pl.LazyFrame({"SK_ID_BUREAU": [1, 1, 1], "MONTHS_BALANCE": [0, -1, -2]})
    assert enforce_point_in_time(bb, "bureau_balance").collect()["MONTHS_BALANCE"].to_list() == [
        -1,
        -2,
    ]


def test_previous_sentinels_are_not_point_in_time_violations() -> None:
    previous = pl.LazyFrame(
        {
            "DAYS_DECISION": [-10],
            "DAYS_FIRST_DRAWING": [float(SENTINEL_DAYS)],
            "DAYS_FIRST_DUE": [-5.0],
            "DAYS_LAST_DUE_1ST_VERSION": [120.0],
            "DAYS_LAST_DUE": [float(SENTINEL_DAYS)],
            "DAYS_TERMINATION": [float(SENTINEL_DAYS)],
        }
    )
    cleaned = clean_secondary(previous, "previous_application")
    assert sum(count_point_in_time_violations(cleaned, "previous_application").values()) == 0
    row = cleaned.collect().row(0, named=True)
    assert row["DAYS_FIRST_DRAWING"] is None
    assert row["DAYS_LAST_DUE_1ST_VERSION"] == 120.0  # échéance prévue : conservée


def test_violation_counts() -> None:
    inst = pl.LazyFrame({"DAYS_INSTALMENT": [-1.0, 3.0], "DAYS_ENTRY_PAYMENT": [2.0, -1.0]})
    assert count_point_in_time_violations(inst, "installments_payments") == {
        "DAYS_INSTALMENT": 1,
        "DAYS_ENTRY_PAYMENT": 1,
    }
    assert count_point_in_time_violations(inst, "unknown_table") == {}
