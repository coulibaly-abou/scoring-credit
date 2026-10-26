"""Baseline « legacy » simulée (décision D6).

Le scoring actuel de la banque n'est pas disponible. On le simule par une
logistique sur 5 variables brutes de la demande, sans historique de crédit ni
score externe : c'est l'ordre de grandeur d'une grille ancienne, construite à
partir du seul formulaire. Le gain du nouveau système se mesure contre elle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

LOG_COLUMNS = ("AMT_INCOME_TOTAL", "AMT_CREDIT")


def make_legacy_model(features: list[str], df: pl.DataFrame) -> Pipeline:
    """Pipeline : imputation médiane (+ indicateur), log des montants, standardisation."""
    numeric = [f for f in features if df.schema[f] != pl.String]
    categorical = [f for f in features if df.schema[f] == pl.String]
    log_cols = [c for c in numeric if c in LOG_COLUMNS]
    other = [c for c in numeric if c not in LOG_COLUMNS]
    preprocess = ColumnTransformer(
        [
            (
                "log",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    FunctionTransformer(np.log1p),
                    StandardScaler(),
                ),
                log_cols,
            ),
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                other,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), categorical),
        ]
    )
    return Pipeline([("prep", preprocess), ("logit", LogisticRegression(max_iter=1000))])


def to_pandas(df: pl.DataFrame, features: list[str]) -> pd.DataFrame:
    """Sous-table pandas attendue par scikit-learn."""
    return df.select(features).to_pandas()
