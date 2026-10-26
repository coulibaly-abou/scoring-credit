"""Conversion CSV → Parquet.

Les CSV sont lus en flux (``scan_csv`` puis ``sink_parquet``) : ``bureau_balance``
(environ 27 M lignes) ne tient pas confortablement en mémoire sur un portable.
L'inférence de types parcourt le fichier entier (``infer_schema_length=None``) :
sur un échantillon, une colonne entière au début et décimale plus loin ferait
échouer la conversion, ou pire, tronquerait des valeurs.

La conversion ne nettoie rien. Les sentinelles (``DAYS_EMPLOYED = 365243``,
``XNA``) sont conservées telles quelles et traitées en Phase 2, pour que la
couche brute reste fidèle à la source.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from scoring.config import Config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ConversionReport:
    """Résultat de la conversion d'une table."""

    table: str
    path: Path
    n_rows: int
    n_columns: int


def csv_to_parquet(csv_path: Path, parquet_path: Path, encoding: str = "utf8") -> tuple[int, int]:
    """Convertit un CSV en Parquet compressé (zstd).

    Args:
        csv_path: fichier source.
        parquet_path: fichier cible (répertoires créés si besoin).
        encoding: ``utf8`` (lecture en flux) ou autre encodage (lecture en mémoire,
            réservée aux petits fichiers comme le dictionnaire des colonnes).

    Returns:
        ``(n_lignes, n_colonnes)`` relus depuis le Parquet écrit.
    """
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if encoding == "utf8":
        pl.scan_csv(csv_path, infer_schema_length=None).sink_parquet(
            parquet_path, compression="zstd"
        )
    else:
        pl.read_csv(csv_path, encoding=encoding, infer_schema_length=None).write_parquet(
            parquet_path, compression="zstd"
        )
    lf = pl.scan_parquet(parquet_path)
    n_rows = lf.select(pl.len()).collect().item()
    return int(n_rows), len(lf.collect_schema())


def convert_all(cfg: Config, tables: list[str] | None = None) -> list[ConversionReport]:
    """Convertit les tables déclarées dans ``configs/base.yaml``.

    Les Parquet sont écrits dans ``data/interim/<table>.parquet``.

    Args:
        cfg: configuration chargée.
        tables: sous-ensemble de tables ; toutes si ``None``.
    """
    reports: list[ConversionReport] = []
    for name in tables or list(cfg.tables):
        table = cfg.tables[name]
        source = cfg.paths.raw / table.file
        target = cfg.paths.interim / f"{name}.parquet"
        logger.info("Conversion %s → %s", source.name, target)
        n_rows, n_cols = csv_to_parquet(source, target, encoding=table.encoding)
        logger.info("%s : %d lignes x %d colonnes", name, n_rows, n_cols)
        reports.append(ConversionReport(name, target, n_rows, n_cols))
    return reports
