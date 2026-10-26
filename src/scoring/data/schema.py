"""Contrat de schéma des tables (« schema lock »).

Principe : après la première conversion, le schéma observé de chaque table
(colonnes et types) est figé dans ``configs/schemas/<table>.yaml`` et versionné.
Toute exécution ultérieure est validée contre ce contrat. Une colonne disparue,
un type changé, une clé dupliquée ou une cible non binaire bloque le pipeline
au lieu de se propager en silence jusqu'au modèle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import polars as pl
import yaml

from scoring.config import TableConfig


class Severity(StrEnum):
    """Gravité d'un écart au contrat."""

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    """Écart constaté entre une table et son contrat."""

    severity: Severity
    check: str
    message: str


@dataclass
class ValidationReport:
    """Ensemble des écarts d'une table."""

    table: str
    issues: list[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Vrai si aucun écart bloquant."""
        return not any(i.severity is Severity.ERROR for i in self.issues)

    def add(self, severity: Severity, check: str, message: str) -> None:
        """Ajoute un écart au rapport."""
        self.issues.append(Issue(severity, check, message))


def snapshot_schema(lf: pl.LazyFrame) -> dict[str, str]:
    """Retourne le schéma observé ``{colonne: type polars}`` dans l'ordre des colonnes."""
    return {name: str(dtype) for name, dtype in lf.collect_schema().items()}


def write_schema(schema: dict[str, str], path: Path) -> None:
    """Écrit un contrat de schéma YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump({"columns": schema}, fh, sort_keys=False, allow_unicode=True)


def read_schema(path: Path) -> dict[str, str]:
    """Lit un contrat de schéma YAML."""
    with path.open(encoding="utf-8") as fh:
        content = yaml.safe_load(fh)
    columns: dict[str, str] = content["columns"]
    return columns


def validate_table(
    name: str,
    lf: pl.LazyFrame,
    table: TableConfig,
    expected_schema: dict[str, str] | None,
) -> ValidationReport:
    """Valide une table contre son contrat.

    Contrôles :
      - colonnes attendues présentes, types identiques (erreur) ;
      - colonnes inattendues (avertissement : ajout non bloquant, mais à revoir) ;
      - clé primaire non nulle et unique (erreur) ;
      - cible strictement binaire {0, 1} et sans manquant (erreur).

    Args:
        name: nom logique de la table.
        lf: table à valider.
        table: configuration de la table (clé, cible).
        expected_schema: contrat figé ; ``None`` désactive les contrôles de schéma.
    """
    report = ValidationReport(name)
    observed = snapshot_schema(lf)

    if expected_schema is not None:
        for col, dtype in expected_schema.items():
            if col not in observed:
                report.add(Severity.ERROR, "missing_column", f"colonne absente : {col}")
            elif observed[col] != dtype:
                report.add(
                    Severity.ERROR,
                    "dtype_mismatch",
                    f"{col} : attendu {dtype}, observé {observed[col]}",
                )
        for col in observed.keys() - expected_schema.keys():
            report.add(Severity.WARNING, "unexpected_column", f"colonne inattendue : {col}")

    missing_keys = [k for k in table.key if k not in observed]
    if missing_keys:
        report.add(Severity.ERROR, "key", f"colonnes de clé absentes : {missing_keys}")
    elif table.key:
        stats = lf.select(
            pl.len().alias("n"),
            pl.struct(table.key).n_unique().alias("n_unique"),
            pl.any_horizontal(pl.col(table.key).is_null()).sum().alias("n_null"),
        ).collect()
        n, n_unique, n_null = stats.row(0)
        if n_null:
            report.add(Severity.ERROR, "key_null", f"{n_null} clés {table.key} nulles")
        if n_unique != n:
            report.add(Severity.ERROR, "key_duplicate", f"{n - n_unique} doublons sur {table.key}")

    if table.target is not None:
        if table.target not in observed:
            report.add(Severity.ERROR, "target", f"cible absente : {table.target}")
        else:
            values = lf.select(pl.col(table.target).unique()).collect().to_series().to_list()
            if not set(values) <= {0, 1} or None in values:
                report.add(
                    Severity.ERROR,
                    "target_domain",
                    f"{table.target} doit être binaire sans manquant, valeurs : {sorted(map(str, values))}",
                )
    return report
