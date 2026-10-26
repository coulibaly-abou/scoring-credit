"""Nettoyage des tables brutes et règle anti-fuite (point-in-time).

Toutes les règles sont déclarées ici, en constantes, pour être auditables en un
seul endroit et testées. Aucune n'invente de valeur : les anomalies deviennent
des manquants (traités comme classe à part en Phase 4), jamais des imputations.

Règle anti-fuite (docs/00_cadrage.md §3) : T0 est la date de la demande et toutes
les dates sont relatives à T0. Un fait *réalisé* daté après T0 (> 0) est une
information indisponible au moment de la décision : il est neutralisé. Les dates
*contractuelles prévues* (ex. ``DAYS_CREDIT_ENDDATE`` > 0) restent autorisées.
"""

from __future__ import annotations

import polars as pl

SENTINEL_DAYS = 365243
"""Valeur codant « sans objet » dans les colonnes DAYS_* (≈ 1000 ans)."""

SENTINEL_COLUMNS: dict[str, list[str]] = {
    "application": ["DAYS_EMPLOYED"],
    "previous_application": [
        "DAYS_FIRST_DRAWING",
        "DAYS_FIRST_DUE",
        "DAYS_LAST_DUE_1ST_VERSION",
        "DAYS_LAST_DUE",
        "DAYS_TERMINATION",
    ],
}

REALISED_DATE_COLUMNS: dict[str, list[str]] = {
    "bureau": ["DAYS_CREDIT", "DAYS_ENDDATE_FACT", "DAYS_CREDIT_UPDATE"],
    "previous_application": [
        "DAYS_DECISION",
        "DAYS_FIRST_DRAWING",
        "DAYS_FIRST_DUE",
        "DAYS_LAST_DUE",
        "DAYS_TERMINATION",
    ],
    "installments_payments": ["DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"],
}
"""Dates de faits réalisés : doivent être ≤ 0 (au plus tard le jour de la demande)."""

MONTHLY_TABLES = ("bureau_balance", "pos_cash_balance", "credit_card_balance")
"""Tables mensuelles : seuls les mois strictement antérieurs (``MONTHS_BALANCE`` < 0) sont
gardés. Le mois 0, celui de la demande, peut agréger des événements postérieurs à T0."""

UNKNOWN_CATEGORIES = ("XNA", "Unknown")
"""Modalités codant un manquant dans les colonnes texte de ``application``."""


def nullify_sentinels(lf: pl.LazyFrame, columns: list[str]) -> pl.LazyFrame:
    """Remplace la sentinelle 365243 par un manquant dans ``columns``."""
    return lf.with_columns(
        pl.when(pl.col(c) == SENTINEL_DAYS).then(None).otherwise(pl.col(c)).alias(c)
        for c in columns
    )


def enforce_point_in_time(lf: pl.LazyFrame, table: str) -> pl.LazyFrame:
    """Neutralise toute information postérieure à T0 pour une table secondaire.

    - dates de faits réalisés > 0 : mises à manquant (la ligne reste, car le reste
      de l'information est antérieur à T0) ;
    - tables mensuelles : lignes ``MONTHS_BALANCE >= 0`` supprimées.
    """
    if table in MONTHLY_TABLES:
        lf = lf.filter(pl.col("MONTHS_BALANCE") < 0)
    return lf.with_columns(
        pl.when(pl.col(c) > 0).then(None).otherwise(pl.col(c)).alias(c)
        for c in REALISED_DATE_COLUMNS.get(table, [])
    )


def count_point_in_time_violations(lf: pl.LazyFrame, table: str) -> dict[str, int]:
    """Compte les valeurs postérieures à T0, par colonne (pour le rapport qualité)."""
    exprs = [(pl.col(c) > 0).sum().alias(c) for c in REALISED_DATE_COLUMNS.get(table, [])]
    if table in MONTHLY_TABLES:
        exprs.append((pl.col("MONTHS_BALANCE") >= 0).sum().alias("MONTHS_BALANCE"))
    if not exprs:
        return {}
    return {k: int(v) for k, v in lf.select(exprs).collect().row(0, named=True).items()}


def clean_application(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Nettoie ``application_train`` / ``application_test``.

    - exclusion des ``CODE_GENDER = 'XNA'`` (décision D4, 4 lignes) ;
    - ``DAYS_EMPLOYED = 365243`` → manquant, avec l'indicateur ``DAYS_EMPLOYED_ANOM``.
      L'information est conservée car cette population (retraités, sans emploi) a
      un taux de défaut nettement plus bas ;
    - modalités ``XNA`` / ``Unknown`` → manquant dans les colonnes texte.
    """
    string_cols = [n for n, t in lf.collect_schema().items() if t == pl.String]
    return (
        lf.filter(pl.col("CODE_GENDER") != "XNA")
        .with_columns(
            (pl.col("DAYS_EMPLOYED") == SENTINEL_DAYS).cast(pl.Int8).alias("DAYS_EMPLOYED_ANOM")
        )
        .pipe(nullify_sentinels, SENTINEL_COLUMNS["application"])
        .with_columns(
            pl.when(pl.col(c).is_in(UNKNOWN_CATEGORIES)).then(None).otherwise(pl.col(c)).alias(c)
            for c in string_cols
        )
    )


def clean_secondary(lf: pl.LazyFrame, table: str) -> pl.LazyFrame:
    """Nettoie une table secondaire : sentinelles puis règle point-in-time."""
    lf = nullify_sentinels(lf, SENTINEL_COLUMNS.get(table, []))
    return enforce_point_in_time(lf, table)
