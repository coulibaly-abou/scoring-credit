"""Découpage train / validation / test et validation croisée sans contamination.

Deux principes (docs/03_validation.md) :

1. **Découpage par personne.** Une même personne peut déposer plusieurs demandes
   (environ 7 % des lignes). Ses demandes sont fortement corrélées (si l'une est en
   défaut, l'autre l'est 4 fois plus souvent que la moyenne). Placer l'une en train
   et l'autre en test surestime la performance. Les demandes d'une même personne
   restent donc toujours dans le même bloc.
2. **Préprocessing ajusté dans chaque pli.** Binning, WOE, imputation, sélection :
   tout ce qui apprend des données est réajusté sur le seul pli d'apprentissage,
   via un ``clone`` de pipeline neuf par pli.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

KEY = "SK_ID_CURR"
SPLIT_TEST, SPLIT_VALIDATION, SPLIT_TRAIN = "test", "validation", "train"


def to_numeric_matrix(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Matrice numérique ; les colonnes texte reçoivent des codes **communs** à tous les appels.

    Les codes sont ceux de l'ordre alphabétique des modalités observées dans ``df``.
    Pour comparer deux populations, appeler cette fonction sur leur concaténation :
    encoder chaque population séparément donne des codes incohérents (la même modalité
    reçoit deux codes), ce qui fabrique une séparation artificielle.
    """
    exprs = [
        (
            pl.col(c).rank("dense").cast(pl.Float64)
            if df.schema[c] == pl.String
            else pl.col(c).cast(pl.Float64)
        )
        for c in columns
    ]
    return df.select(exprs).to_numpy()


def person_signature(df: pl.DataFrame) -> pl.Series:
    """Identifiant approché de la personne derrière une demande.

    Les dates sont relatives à la demande, mais leurs **différences** ne dépendent
    pas de la date de la demande : (naissance - délivrance de la pièce d'identité) et
    (naissance - enregistrement) sont constantes pour une même personne. Combinées
    au sexe, elles forment une signature quasi unique.

    Limite : deux personnes distinctes peuvent partager une signature (faux
    positif, sans gravité : elles sont simplement gardées ensemble), et une
    personne qui a changé de pièce d'identité entre deux demandes n'est pas
    reconnue (faux négatif : biais résiduel).
    """
    return df.select(
        pl.concat_str(
            [
                pl.col("CODE_GENDER").fill_null("?"),
                (pl.col("DAYS_BIRTH") - pl.col("DAYS_ID_PUBLISH")).cast(pl.Int64),
                (pl.col("DAYS_BIRTH") - pl.col("DAYS_REGISTRATION")).cast(pl.Int64),
            ],
            separator="|",
        ).alias("group_id")
    ).to_series()


def make_strata(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Code entier par combinaison de modalités (ex. défaut x type de contrat)."""
    combined = df.select(
        pl.concat_str([pl.col(c).cast(pl.String).fill_null("?") for c in columns], separator="|")
        .rank("dense")
        .alias("strata")
    )
    return np.asarray(combined.to_series().to_numpy())


def _group_folds(strata: np.ndarray, groups: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """Numéro de pli (0..n_splits-1) de chaque ligne, stratifié et par groupe."""
    folds = np.full(len(strata), -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, idx) in enumerate(splitter.split(np.zeros(len(strata)), strata, groups)):
        folds[idx] = fold
    return folds


def assign_splits(
    df: pl.DataFrame, strata_columns: list[str], holdout_folds: int, cv_folds: int, seed: int
) -> pl.DataFrame:
    """Affecte chaque demande à ``train`` / ``validation`` / ``test`` et à un pli de CV.

    Le bloc 0 du découpage externe est le test et le bloc 1 la validation ; les
    autres forment le train, lui-même redécoupé en ``cv_folds`` plis (toujours par
    groupe-personne et stratifié). Le résultat ne dépend que des données et de la
    graine : l'entrée est triée par clé.

    Returns:
        ``SK_ID_CURR``, ``group_id``, ``split``, ``cv_fold`` (manquant hors train).
    """
    df = df.sort(KEY)
    groups = person_signature(df).to_numpy()
    strata = make_strata(df, strata_columns)
    outer = _group_folds(strata, groups, holdout_folds, seed)
    split = np.where(outer == 0, SPLIT_TEST, np.where(outer == 1, SPLIT_VALIDATION, SPLIT_TRAIN))

    cv_fold = np.full(len(df), -1, dtype=np.int64)
    train = split == SPLIT_TRAIN
    cv_fold[train] = _group_folds(strata[train], groups[train], cv_folds, seed)
    return pl.DataFrame(
        {
            KEY: df[KEY],
            "group_id": groups,
            "split": split,
            "cv_fold": pl.Series(cv_fold).replace(-1, None),
        }
    )


def summarize_splits(df: pl.DataFrame, splits: pl.DataFrame) -> dict[str, Any]:
    """Volumes, taux de défaut et contrôles d'étanchéité par bloc."""
    joined = df.select(KEY, "TARGET", "NAME_CONTRACT_TYPE").join(splits, on=KEY)
    by_split = (
        joined.group_by("split")
        .agg(
            pl.len().alias("n"),
            pl.col("TARGET").mean().alias("bad_rate"),
            (pl.col("NAME_CONTRACT_TYPE") == "Revolving loans").mean().alias("revolving_share"),
        )
        .sort("split")
    )
    by_fold = (
        joined.filter(pl.col("cv_fold").is_not_null())
        .group_by("cv_fold")
        .agg(pl.len().alias("n"), pl.col("TARGET").mean().alias("bad_rate"))
        .sort("cv_fold")
    )
    leaking = (
        joined.group_by("group_id")
        .agg(pl.col("split").n_unique().alias("k"))
        .filter(pl.col("k") > 1)
    )
    leaking_cv = (
        joined.filter(pl.col("cv_fold").is_not_null())
        .group_by("group_id")
        .agg(pl.col("cv_fold").n_unique().alias("k"))
        .filter(pl.col("k") > 1)
    )
    return {
        "splits": by_split.to_dicts(),
        "cv_folds": by_fold.to_dicts(),
        "multi_application_rows": int(joined["group_id"].is_duplicated().sum()),
        "groups_spanning_splits": leaking.height,
        "groups_spanning_cv_folds": leaking_cv.height,
    }


def out_of_fold_predict(estimator: Any, X: Any, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Prédictions hors pli : un pipeline **neuf** est ajusté sur chaque pli d'apprentissage.

    C'est la garantie anti-contamination : un ``estimator`` qui contient du
    préprocessing (binning, WOE, imputation) ne voit jamais les lignes qu'il prédit.

    Args:
        estimator: estimateur ou ``Pipeline`` scikit-learn non ajusté.
        X: variables (indexables par tableau d'indices).
        y: cible binaire.
        folds: numéro de pli de chaque ligne (0..k-1).

    Returns:
        Probabilité de défaut hors pli pour chaque ligne.
    """
    oof = np.full(len(y), np.nan)
    for fold in np.unique(folds):
        valid = folds == fold
        model = clone(estimator).fit(X[~valid], y[~valid])
        oof[valid] = model.predict_proba(X[valid])[:, 1]
    return oof


# --- Décalage de population (train vs nouvelle population) ----------------------


def adversarial_oof(estimator: Any, X_ref: Any, X_new: Any, n_splits: int, seed: int) -> np.ndarray:
    """Probabilité hors pli qu'une ligne appartienne à la nouvelle population.

    Validation adversariale : un classifieur tente de distinguer la population de
    référence (``X_ref``) de la nouvelle (``X_new``). Une AUC de 0,5 signifie des
    populations indiscernables ; proche de 1, une rupture forte.

    Returns:
        Probabilités pour les lignes de ``X_ref`` puis de ``X_new``.
    """
    X = np.vstack([X_ref, X_new])
    y = np.r_[np.zeros(len(X_ref)), np.ones(len(X_new))]
    oof = np.full(len(y), np.nan)
    for train_idx, valid_idx in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(
        X, y
    ):
        model = clone(estimator).fit(X[train_idx], y[train_idx])
        oof[valid_idx] = model.predict_proba(X[valid_idx])[:, 1]
    return oof


def importance_weights(p_new: np.ndarray, clip_quantile: float = 0.999) -> np.ndarray:
    """Poids de repondération p / (1 - p) d'une ligne de référence vers la nouvelle population.

    Les poids extrêmes sont écrêtés au quantile ``clip_quantile`` : sans cela,
    quelques lignes porteraient toute l'évaluation.
    """
    p = np.clip(p_new, 1e-6, 1 - 1e-6)
    w = p / (1 - p)
    return np.asarray(np.minimum(w, np.quantile(w, clip_quantile)), dtype=float)


def effective_sample_size(weights: np.ndarray) -> float:
    """Taille d'échantillon effective de Kish : (Σw)² / Σw²."""
    return float(weights.sum() ** 2 / (weights**2).sum())
