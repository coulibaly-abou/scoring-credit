"""Rapport de qualité des données brutes (Phase 2).

Complète le contrat de schéma (``scoring.data.schema``) par des contrôles de
contenu : cohérence temporelle, sentinelles, intégrité référentielle, doublons
et bornes métier. Le rapport est descriptif : les corrections sont appliquées
par ``scoring.data.cleaning``, et ce rapport en garde la trace chiffrée.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from scoring.data.cleaning import (
    SENTINEL_COLUMNS,
    SENTINEL_DAYS,
    UNKNOWN_CATEGORIES,
    count_point_in_time_violations,
    nullify_sentinels,
)

CANDIDATE_KEYS: dict[str, list[str]] = {
    "installments_payments": ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"],
    "pos_cash_balance": ["SK_ID_PREV", "MONTHS_BALANCE"],
    "credit_card_balance": ["SK_ID_PREV", "MONTHS_BALANCE"],
}

REFERENCES: list[tuple[str, str, str]] = [
    # (table enfant, colonne, table parent)
    ("bureau", "SK_ID_CURR", "application"),
    ("previous_application", "SK_ID_CURR", "application"),
    ("installments_payments", "SK_ID_CURR", "application"),
    ("pos_cash_balance", "SK_ID_CURR", "application"),
    ("credit_card_balance", "SK_ID_CURR", "application"),
    ("bureau_balance", "SK_ID_BUREAU", "bureau"),
    ("installments_payments", "SK_ID_PREV", "previous_application"),
    ("pos_cash_balance", "SK_ID_PREV", "previous_application"),
    ("credit_card_balance", "SK_ID_PREV", "previous_application"),
]


def completeness(lf: pl.LazyFrame) -> dict[str, Any]:
    """Volumétrie et taux de manquants (global et colonnes > 50 %)."""
    df = lf.collect()
    nulls = df.null_count().row(0, named=True)
    rates = {c: n / df.height for c, n in nulls.items()} if df.height else {}
    return {
        "n_rows": df.height,
        "n_columns": df.width,
        "null_share": sum(nulls.values()) / max(df.height * df.width, 1),
        "columns_over_50pct_null": sorted(c for c, r in rates.items() if r > 0.5),
    }


def duplicate_rate(lf: pl.LazyFrame, columns: list[str]) -> dict[str, int]:
    """Nombre de lignes et de doublons sur une combinaison de colonnes."""
    n, n_unique = lf.select(pl.len(), pl.struct(columns).n_unique()).collect().row(0)
    return {"n_rows": int(n), "duplicates": int(n - n_unique)}


def orphan_rate(child: pl.LazyFrame, column: str, parent_ids: pl.Series) -> dict[str, float]:
    """Lignes de ``child`` dont ``column`` n'existe pas dans la table parente."""
    n, orphans = (
        child.select(pl.len(), (~pl.col(column).is_in(parent_ids.implode())).sum()).collect().row(0)
    )
    return {"n_rows": int(n), "orphans": int(orphans), "orphan_share": orphans / max(n, 1)}


def application_checks(application: pl.LazyFrame) -> dict[str, Any]:
    """Contrôles spécifiques à la demande : bornes métier, sentinelles, doublons."""
    schema = application.collect_schema()
    string_cols = [c for c, t in schema.items() if t == pl.String]
    features = [c for c in schema.names() if c not in ("SK_ID_CURR", "TARGET")]
    stats = application.select(
        (pl.col("DAYS_EMPLOYED") == SENTINEL_DAYS).sum().alias("days_employed_sentinel"),
        (-pl.col("DAYS_BIRTH") / 365.25).min().alias("age_min"),
        (-pl.col("DAYS_BIRTH") / 365.25).max().alias("age_max"),
        pl.col("AMT_INCOME_TOTAL").max().alias("income_max"),
        pl.col("AMT_INCOME_TOTAL").quantile(0.999).alias("income_p999"),
        pl.sum_horizontal(
            (pl.col(c) < 0).sum()
            for c in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE")
        ).alias("negative_amounts"),
        (pl.col("AMT_CREDIT") < pl.col("AMT_ANNUITY")).sum().alias("annuity_above_credit"),
    ).collect()
    unknown = (
        application.select(pl.col(c).is_in(UNKNOWN_CATEGORIES).sum().alias(c) for c in string_cols)
        .collect()
        .row(0, named=True)
    )
    return {
        **{k: float(v) for k, v in stats.row(0, named=True).items()},
        "unknown_categories": {c: int(n) for c, n in unknown.items() if n},
        "duplicates_excluding_id": duplicate_rate(application, features)["duplicates"],
    }


def run_quality_checks(tables: dict[str, pl.LazyFrame]) -> dict[str, Any]:
    """Exécute tous les contrôles sur les tables brutes (non nettoyées).

    Args:
        tables: tables ``interim`` par nom logique ; ``application_train`` et
            ``application_test`` sont réunies sous ``application`` pour l'intégrité.
    """
    application = pl.concat(
        [tables["application_train"], tables["application_test"]], how="diagonal"
    )
    ids = {
        "application": application.select("SK_ID_CURR").collect().to_series(),
        "bureau": tables["bureau"].select("SK_ID_BUREAU").collect().to_series(),
        "previous_application": tables["previous_application"]
        .select("SK_ID_PREV")
        .collect()
        .to_series(),
    }
    secondary = [
        t for t in tables if not t.startswith("application") and t != "columns_description"
    ]
    return {
        "completeness": {t: completeness(tables[t]) for t in tables if t != "columns_description"},
        # Compté après neutralisation des sentinelles : 365243 signifie « sans objet »,
        # pas une date future.
        "point_in_time_violations": {
            t: v
            for t in secondary
            if (
                v := count_point_in_time_violations(
                    nullify_sentinels(tables[t], SENTINEL_COLUMNS.get(t, [])), t
                )
            )
        },
        "sentinels": {
            t: tables[t]
            .select((pl.col(c) == SENTINEL_DAYS).sum().alias(c) for c in cols)
            .collect()
            .row(0, named=True)
            for t, cols in SENTINEL_COLUMNS.items()
            if t in tables
        },
        "referential_integrity": {
            f"{child}.{col} -> {parent}": orphan_rate(tables[child], col, ids[parent])
            for child, col, parent in REFERENCES
        },
        "candidate_keys": {
            t: {"key": key, **duplicate_rate(tables[t], key)} for t, key in CANDIDATE_KEYS.items()
        },
        "application_train": application_checks(tables["application_train"]),
    }
