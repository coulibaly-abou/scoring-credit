from __future__ import annotations

from pathlib import Path

import polars as pl

from scoring.data.convert import convert_all, csv_to_parquet


def test_roundtrip_preserves_values(tmp_path: Path, application_df: pl.DataFrame) -> None:
    csv = tmp_path / "application_train.csv"
    application_df.write_csv(csv)
    target = tmp_path / "out" / "application_train.parquet"

    assert csv_to_parquet(csv, target) == (4, 5)
    assert pl.read_parquet(target).equals(application_df)


def test_sentinel_is_kept_raw(tmp_path: Path, application_df: pl.DataFrame) -> None:
    # La couche brute ne nettoie pas : DAYS_EMPLOYED = 365243 est traité en Phase 2.
    csv = tmp_path / "a.csv"
    application_df.write_csv(csv)
    csv_to_parquet(csv, tmp_path / "a.parquet")
    assert 365243 in pl.read_parquet(tmp_path / "a.parquet")["DAYS_EMPLOYED"].to_list()


def test_full_scan_type_inference(tmp_path: Path) -> None:
    # Une colonne entière sur les premières lignes et décimale à la fin ne doit pas
    # être inférée en entier (ce qui ferait échouer ou tronquer la conversion).
    csv = tmp_path / "late_float.csv"
    csv.write_text("x\n" + "1\n" * 5000 + "2.5\n", encoding="utf-8")
    csv_to_parquet(csv, tmp_path / "late_float.parquet")
    column = pl.read_parquet(tmp_path / "late_float.parquet")["x"]
    assert column.dtype == pl.Float64
    assert column[-1] == 2.5


def test_latin1_file(tmp_path: Path) -> None:
    csv = tmp_path / "desc.csv"
    csv.write_bytes("Row,Description\nAMT_CREDIT,Crédit accordé\n".encode("latin1"))
    csv_to_parquet(csv, tmp_path / "desc.parquet", encoding="latin1")
    assert pl.read_parquet(tmp_path / "desc.parquet")["Description"][0] == "Crédit accordé"


def test_convert_all_writes_interim(cfg, application_df: pl.DataFrame) -> None:
    cfg.paths.raw.mkdir(parents=True)
    application_df.write_csv(cfg.paths.raw / "application_train.csv")

    [report] = convert_all(cfg, tables=["application_train"])

    assert report.path == cfg.paths.interim / "application_train.parquet"
    assert (report.n_rows, report.n_columns) == (4, 5)
