"""Analyses exploratoires univariées et bivariées vs la cible.

Les fonctions renvoient des tables agrégées (jamais de données individuelles),
versionnables dans ``reports/`` et reprises dans le dossier de modélisation.

L'AUC univariée sert ici de **filtre anti-fuite**, pas de critère de sélection
(la sélection se fera par IV sur le seul échantillon d'apprentissage en Phase 4).
Une variable seule qui discrimine presque aussi bien qu'un modèle complet est
suspecte : elle encode souvent une information postérieure à la décision.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

LEAKAGE_AUC_THRESHOLD = 0.70
"""Au-delà, revue obligatoire : le meilleur modèle public complet atteint environ 0,80."""

RARE_MODALITY_SHARE = 0.01


def target_summary(df: pl.DataFrame, target: str = "TARGET") -> dict[str, float]:
    """Taux de défaut et ratio de déséquilibre."""
    n = df.height
    n_bad = int(df[target].sum())
    return {
        "n": n,
        "n_bad": n_bad,
        "bad_rate": n_bad / n,
        "good_bad_ratio": (n - n_bad) / max(n_bad, 1),
    }


def univariate_numeric(
    df: pl.DataFrame, target: str = "TARGET", exclude: tuple[str, ...] = ("SK_ID_CURR",)
) -> pl.DataFrame:
    """Profil et pouvoir discriminant de chaque variable numérique.

    Colonnes produites :
      - ``missing_rate`` ; ``bad_rate_missing`` / ``bad_rate_present`` : le manquant
        est-il informatif ?
      - ``auc`` : AUC orientée (≥ 0,5) calculée sur les valeurs présentes ;
        ``direction`` : +1 si le risque croît avec la variable ;
      - ``leakage_flag`` : AUC ≥ ``LEAKAGE_AUC_THRESHOLD``.
    """
    y = df[target].to_numpy()
    rows = []
    for col in df.columns:
        if col in (target, *exclude) or not df[col].dtype.is_numeric():
            continue
        x = df[col].cast(pl.Float64).fill_nan(None)
        present = x.is_not_null().to_numpy()
        auc, direction = np.nan, 0
        if present.sum() > 0 and len(np.unique(y[present])) == 2 and x.n_unique() > 1:
            raw_auc = float(roc_auc_score(y[present], x.to_numpy()[present]))
            auc, direction = max(raw_auc, 1 - raw_auc), (1 if raw_auc >= 0.5 else -1)
        rows.append(
            {
                "feature": col,
                "missing_rate": 1 - present.mean(),
                "n_unique": x.n_unique(),
                "median": x.median(),
                "bad_rate_missing": y[~present].mean() if (~present).any() else None,
                "bad_rate_present": y[present].mean() if present.any() else None,
                "auc": auc,
                "direction": direction,
            }
        )
    return (
        pl.DataFrame(rows)
        .with_columns((pl.col("auc") >= LEAKAGE_AUC_THRESHOLD).alias("leakage_flag"))
        .sort("auc", descending=True, nulls_last=True)
    )


def categorical_profile(df: pl.DataFrame, target: str = "TARGET") -> pl.DataFrame:
    """Taux de défaut par modalité des variables texte, modalités rares signalées."""
    frames = []
    for col in (c for c in df.columns if df[c].dtype == pl.String):
        frames.append(
            df.group_by(pl.col(col).alias("modality"))
            .agg(pl.len().alias("n"), pl.col(target).mean().alias("bad_rate"))
            .with_columns(
                pl.lit(col).alias("feature"),
                (pl.col("n") / df.height).alias("share"),
                pl.col("modality").fill_null("<manquant>"),
            )
        )
    if not frames:
        return pl.DataFrame()
    return (
        pl.concat(frames)
        .with_columns((pl.col("share") < RARE_MODALITY_SHARE).alias("rare"))
        .select("feature", "modality", "n", "share", "bad_rate", "rare")
        .sort("feature", "bad_rate")
    )
