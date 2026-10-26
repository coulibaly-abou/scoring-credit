from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from scoring.cli import main
from scoring.config import ROOT_ENV_VAR


@pytest.fixture
def cli_root(monkeypatch: pytest.MonkeyPatch, project_root: Path, application_df: pl.DataFrame):
    monkeypatch.setenv(ROOT_ENV_VAR, str(project_root))
    (project_root / "data" / "raw").mkdir(parents=True)
    application_df.write_csv(project_root / "data" / "raw" / "application_train.csv")
    return project_root


def test_convert_snapshot_validate_pipeline(cli_root: Path) -> None:
    tables = ["--tables", "application_train"]
    assert main(["data", "convert", *tables]) == 0
    assert main(["data", "snapshot-schemas", *tables]) == 0
    assert (cli_root / "configs" / "schemas" / "application_train.yaml").is_file()
    assert main(["data", "validate", *tables]) == 0


def test_snapshot_refuses_to_overwrite_contract(cli_root: Path) -> None:
    tables = ["--tables", "application_train"]
    main(["data", "convert", *tables])
    main(["data", "snapshot-schemas", *tables])
    assert main(["data", "snapshot-schemas", *tables]) == 1
    assert main(["data", "snapshot-schemas", "--overwrite", *tables]) == 0


def test_validate_fails_on_drift(cli_root: Path, application_df: pl.DataFrame) -> None:
    tables = ["--tables", "application_train"]
    main(["data", "convert", *tables])
    main(["data", "snapshot-schemas", *tables])
    pl.concat([application_df, application_df.head(1)]).write_parquet(
        cli_root / "data" / "interim" / "application_train.parquet"
    )
    assert main(["data", "validate", *tables]) == 1


def test_unknown_table(cli_root: Path) -> None:
    assert main(["data", "convert", "--tables", "nope"]) == 2
