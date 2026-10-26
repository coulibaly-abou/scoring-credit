"""Orchestration de la Phase 4 : du bloc train à la liste des variables de la scorecard.

Sorties :
  - ``reports/selection/variables.csv`` : **une ligne par colonne** de la table de
    modélisation, avec son sort final et le motif (piste d'audit complète) ;
  - ``reports/selection/stepwise.csv`` : historique de la sélection pas à pas ;
  - ``reports/selection/binning_tables.csv`` : classes des variables retenues ;
  - ``reports/selection/summary.json`` ;
  - ``artifacts/binning.joblib`` : binnings ajustés sur le train complet (Phase 5).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl

from scoring.config import Config
from scoring.features.binning import (
    apply_category_merges,
    bin_index,
    binning_table,
    fit_binnings,
    information_value,
    min_regular_bin_share,
    observed_trend,
    psi,
    specs_for,
    to_array,
    woe,
)
from scoring.features.selection import (
    FoldData,
    StepwiseResult,
    forward_stepwise,
    prune_correlated,
    univariate_filter,
    variance_inflation,
)
from scoring.validation import SPLIT_TRAIN

logger = logging.getLogger(__name__)

NON_FEATURES = ("SK_ID_CURR", "TARGET")


def load_train(cfg: Config) -> pl.DataFrame:
    """Bloc train de la Phase 3, trié par clé (ordre déterministe)."""
    features = pl.read_parquet(cfg.paths.processed / "features_train.parquet")
    splits = pl.read_parquet(cfg.paths.processed / "splits.parquet")
    return (
        features.join(splits.select("SK_ID_CURR", "split", "cv_fold"), on="SK_ID_CURR")
        .filter(pl.col("split") == SPLIT_TRAIN)
        .drop("split")
        .sort("SK_ID_CURR")
    )


def _woe_matrix(binnings: dict[str, Any], df: pl.DataFrame, names: list[str]) -> np.ndarray:
    return np.column_stack([woe(binnings[n], to_array(df[n])) for n in names])


def run_selection(
    cfg: Config,
    n_jobs: int = -1,
    variant: str = "selection",
    extra_exclude: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Exécute l'entonnoir de sélection et écrit les rapports.

    Args:
        cfg: configuration chargée.
        n_jobs: processus parallèles.
        variant: nom de la variante, qui donne le dossier ``reports/<variant>`` et
            l'artefact ``artifacts/<variant>_binning.joblib``.
        extra_exclude: exclusions supplémentaires ``{colonne: motif}`` (ex. variante
            sans scores externes, risque R5).
    """
    fc = cfg.features
    train = apply_category_merges(load_train(cfg), fc.category_merges)
    new_population = apply_category_merges(
        pl.read_parquet(cfg.paths.processed / "features_test.parquet"), fc.category_merges
    )
    y = train["TARGET"].to_numpy()
    columns = [c for c in train.columns if c not in (*NON_FEATURES, "cv_fold")]

    excluded = {c: r for c in columns if (r := fc.exclusion_reason(c)) is not None}
    excluded.update({c: r for c, r in (extra_exclude or {}).items() if c in columns})
    candidates = [c for c in columns if c not in excluded]
    specs = specs_for(train, candidates, fc.trend_for)
    logger.info(
        "%d colonnes, %d exclues a priori, %d candidates",
        len(columns),
        len(excluded),
        len(candidates),
    )

    full = fit_binnings(train, y, specs, fc.binning, n_jobs)
    folds_ids = sorted(train["cv_fold"].unique().to_list())
    fold_binnings = []
    for k in folds_ids:
        part = train.filter(pl.col("cv_fold") != k)
        fold_binnings.append(
            fit_binnings(part, part["TARGET"].to_numpy(), specs, fc.binning, n_jobs)
        )
        logger.info("Binning du pli %d ajusté", k)

    rows = []
    for spec in specs:
        optb = full[spec.name]
        fold_ivs = np.array([information_value(fb[spec.name]) for fb in fold_binnings])
        iv = information_value(optb)
        rows.append(
            {
                "feature": spec.name,
                "dtype": spec.dtype,
                "trend_imposed": spec.trend,
                "trend_observed": observed_trend(optb),
                "status": optb.status,
                "n_bins": len(optb.splits) + 1,
                "min_bin_share": min_regular_bin_share(optb),
                "iv": iv,
                "iv_fold_mean": float(fold_ivs.mean()),
                "iv_fold_cv": (
                    float(fold_ivs.std() / fold_ivs.mean()) if fold_ivs.mean() > 0 else np.inf
                ),
                "psi_new_population": psi(
                    bin_index(optb, to_array(train[spec.name])),
                    bin_index(optb, to_array(new_population[spec.name])),
                ),
                "sensitive": spec.name in fc.sensitive,
            }
        )
    report = univariate_filter(pl.DataFrame(rows), fc.selection, fc.binning.min_bin_size)
    survivors = report.filter(pl.col("reason").is_null())["feature"].to_list()

    iv_map = dict(zip(report["feature"], report["iv"], strict=True))
    woe_full = {n: woe(full[n], to_array(train[n])) for n in survivors}
    kept, correlated = prune_correlated(woe_full, iv_map, fc.selection.corr_max)
    logger.info(
        "%d variables après filtres univariés, %d après redondance", len(survivors), len(kept)
    )

    stepwise = StepwiseResult()
    if kept:
        folds = []
        for k, fb in zip(folds_ids, fold_binnings, strict=True):
            is_valid = (train["cv_fold"] == k).to_numpy()
            part_tr = train.filter(~pl.Series(is_valid))
            part_va = train.filter(pl.Series(is_valid))
            folds.append(
                FoldData(
                    _woe_matrix(fb, part_tr, kept),
                    y[~is_valid],
                    _woe_matrix(fb, part_va, kept),
                    y[is_valid],
                )
            )
        X_full = np.column_stack([woe_full[n] for n in kept])
        stepwise = forward_stepwise(folds, kept, X_full, fc.selection, n_jobs)
    else:
        logger.warning("Aucune variable ne passe les filtres : sélection pas à pas ignorée")

    selected = stepwise.selected
    order = {name: i + 1 for i, name in enumerate(selected)}
    final = (
        pl.DataFrame({"feature": columns})
        .join(report, on="feature", how="left")
        .with_columns(
            pl.col("feature")
            .replace_strict(excluded, default=None, return_dtype=pl.String)
            .fill_null(pl.col("reason"))
            .alias("reason"),
        )
        .with_columns(
            pl.when(pl.col("feature").is_in(list(correlated)))
            .then(
                pl.lit("redundant_with ")
                + pl.col("feature").replace_strict(correlated, default=None, return_dtype=pl.String)
            )
            .when(pl.col("reason").is_null() & ~pl.col("feature").is_in(selected))
            .then(pl.lit("not_selected_stepwise"))
            .otherwise(pl.col("reason"))
            .alias("reason"),
            pl.col("feature")
            .replace_strict(order, default=None, return_dtype=pl.Int64)
            .alias("stepwise_rank"),
        )
        .sort(["stepwise_rank", "iv"], descending=[False, True], nulls_last=True)
    )

    vif_final = (
        variance_inflation(np.column_stack([woe_full[n] for n in selected]))
        if selected
        else np.ones(0)
    )
    summary = {
        "n_columns": len(columns),
        "n_excluded_a_priori": len(excluded),
        "n_candidates": len(candidates),
        "n_after_univariate": len(survivors),
        "n_after_redundancy": len(kept),
        "n_selected": len(selected),
        "selected": selected,
        "cv_auc": stepwise.steps[-1]["cv_auc"] if stepwise.steps else None,
        "max_vif": float(np.max(vif_final)) if selected else None,
        "reasons": final.group_by("reason").len().sort("len", descending=True).to_dicts(),
    }

    out = cfg.paths.reports / variant
    out.mkdir(parents=True, exist_ok=True)
    final.write_csv(out / "variables.csv")
    pl.DataFrame(stepwise.steps).write_csv(out / "stepwise.csv")
    tables = [binning_table(full[n]).assign(feature=n) for n in selected]
    if tables:
        pd.concat(tables).to_csv(out / "binning_tables.csv", index=False)
    artifact = Path("artifacts") / f"{variant}_binning.joblib"
    (cfg.root / "artifacts").mkdir(exist_ok=True)
    joblib.dump({n: full[n] for n in kept}, cfg.root / artifact)
    summary["artifact"] = artifact.as_posix()
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return summary
