from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from scoring.config import TableConfig
from scoring.data.schema import (
    Severity,
    read_schema,
    snapshot_schema,
    validate_table,
    write_schema,
)

APP = TableConfig(file="application_train.csv", key=["SK_ID_CURR"], target="TARGET")


def _checks(report) -> set[str]:
    return {i.check for i in report.issues if i.severity is Severity.ERROR}


def test_schema_roundtrip_keeps_column_order(tmp_path: Path, application_df: pl.DataFrame) -> None:
    schema = snapshot_schema(application_df.lazy())
    write_schema(schema, tmp_path / "s.yaml")
    assert list(read_schema(tmp_path / "s.yaml")) == application_df.columns


def test_valid_table_passes(application_df: pl.DataFrame) -> None:
    contract = snapshot_schema(application_df.lazy())
    report = validate_table("application_train", application_df.lazy(), APP, contract)
    assert report.ok, report.issues


def test_missing_column(application_df: pl.DataFrame) -> None:
    contract = snapshot_schema(application_df.lazy())
    report = validate_table("t", application_df.drop("AMT_CREDIT").lazy(), APP, contract)
    assert _checks(report) == {"missing_column"}


def test_dtype_drift(application_df: pl.DataFrame) -> None:
    contract = snapshot_schema(application_df.lazy())
    drifted = application_df.with_columns(pl.col("AMT_CREDIT").cast(pl.String))
    assert _checks(validate_table("t", drifted.lazy(), APP, contract)) == {"dtype_mismatch"}


def test_unexpected_column_is_warning_only(application_df: pl.DataFrame) -> None:
    contract = snapshot_schema(application_df.lazy())
    report = validate_table("t", application_df.with_columns(NEW=pl.lit(1)).lazy(), APP, contract)
    assert report.ok
    assert [i.check for i in report.issues] == ["unexpected_column"]


def test_duplicate_key(application_df: pl.DataFrame) -> None:
    duplicated = pl.concat([application_df, application_df.head(1)])
    assert _checks(validate_table("t", duplicated.lazy(), APP, None)) == {"key_duplicate"}


def test_null_key(application_df: pl.DataFrame) -> None:
    nulled = application_df.with_columns(
        pl.when(pl.col("SK_ID_CURR") == 100001)
        .then(None)
        .otherwise(pl.col("SK_ID_CURR"))
        .alias("SK_ID_CURR")
    )
    assert "key_null" in _checks(validate_table("t", nulled.lazy(), APP, None))


def test_composite_key_duplicates() -> None:
    table = TableConfig(file="bb.csv", key=["SK_ID_BUREAU", "MONTHS_BALANCE"])
    df = pl.DataFrame({"SK_ID_BUREAU": [1, 1, 1], "MONTHS_BALANCE": [0, -1, -1]})
    report = validate_table("bureau_balance", df.lazy(), table, None)
    assert _checks(report) == {"key_duplicate"}


@pytest.mark.parametrize("bad_target", [[0, 1, 2, 0], [0, 1, None, 0]])
def test_target_must_be_binary(application_df: pl.DataFrame, bad_target: list[int | None]) -> None:
    df = application_df.with_columns(TARGET=pl.Series(bad_target))
    assert _checks(validate_table("t", df.lazy(), APP, None)) == {"target_domain"}


def test_missing_target(application_df: pl.DataFrame) -> None:
    report = validate_table("t", application_df.drop("TARGET").lazy(), APP, None)
    assert _checks(report) == {"target"}
