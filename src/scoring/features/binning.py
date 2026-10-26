"""Binning optimal supervisé, WOE/IV et stabilité des classes.

Chaque variable est découpée en classes par ``optbinning`` (programmation par
contraintes) :

- **monotonie** du taux de défaut imposée, avec le sens métier quand il est connu
  (``configs/binning.yaml``) : une scorecard ne doit pas attribuer moins de points
  à un retard de 60 jours qu'à un retard de 30 jours, même si l'échantillon le
  suggère par hasard ;
- **taille minimale** de 5 % par classe : des classes trop fines donnent des WOE
  instables et des points de score arbitraires ;
- **manquants en classe à part** : leur risque est mesuré, pas imputé (Phase 2 : le
  manquant est souvent informatif, ex. absence d'historique bureau) ;
- **modalités rares** (< 1 %) regroupées.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from joblib import Parallel, delayed
from optbinning import OptimalBinning

from scoring.config import BinningParams

PSI_EPSILON = 1e-4
"""Lissage des proportions nulles dans le PSI (sinon log(0))."""


@dataclass(frozen=True)
class VariableSpec:
    """Variable candidate et contrainte de monotonie."""

    name: str
    dtype: str  # "numerical" | "categorical"
    trend: str


def to_array(series: pl.Series) -> np.ndarray:
    """Convertit une colonne polars au format attendu par optbinning (manquants = NaN)."""
    if series.dtype == pl.String:
        values = series.to_numpy().astype(object)
        values[series.is_null().to_numpy()] = np.nan
        return values
    return series.cast(pl.Float64).to_numpy()


def apply_category_merges(df: pl.DataFrame, merges: dict[str, dict[str, str]]) -> pl.DataFrame:
    """Regroupe les modalités rares selon ``configs/binning.yaml`` (même règle en production)."""
    present = {col: mapping for col, mapping in merges.items() if col in df.columns}
    return df.with_columns(pl.col(col).replace(mapping) for col, mapping in present.items())


def min_regular_bin_share(optb: OptimalBinning) -> float:
    """Part de la plus petite classe ordinaire non vide (hors classes spéciale et manquante)."""
    table = binning_table(optb)
    regular = table[~table["Bin"].astype(str).isin(["Special", "Missing"]) & (table["Count"] > 0)]
    return float(regular["Count (%)"].min()) if len(regular) else 0.0


def specs_for(df: pl.DataFrame, columns: list[str], trend_for: Any) -> list[VariableSpec]:
    """Construit les spécifications (type et monotonie) des colonnes candidates."""
    specs = []
    for col in columns:
        is_cat = df.schema[col] == pl.String
        specs.append(
            VariableSpec(
                col, "categorical" if is_cat else "numerical", "none" if is_cat else trend_for(col)
            )
        )
    return specs


def fit_variable(
    spec: VariableSpec, x: np.ndarray, y: np.ndarray, params: BinningParams
) -> OptimalBinning:
    """Ajuste le binning optimal d'une variable."""
    optb = OptimalBinning(
        name=spec.name,
        dtype=spec.dtype,
        monotonic_trend=None if spec.dtype == "categorical" else spec.trend,
        min_bin_size=params.min_bin_size,
        max_n_bins=params.max_n_bins,
        max_n_prebins=params.max_n_prebins,
        cat_cutoff=params.cat_cutoff if spec.dtype == "categorical" else None,
        solver="cp",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optb.fit(x, y)
    return optb


def fit_binnings(
    df: pl.DataFrame,
    y: np.ndarray,
    specs: list[VariableSpec],
    params: BinningParams,
    n_jobs: int = -1,
) -> dict[str, OptimalBinning]:
    """Ajuste toutes les variables en parallèle ; renvoie ``{nom: binning}``."""
    fitted = Parallel(n_jobs=n_jobs)(
        delayed(fit_variable)(spec, to_array(df[spec.name]), y, params) for spec in specs
    )
    return {spec.name: optb for spec, optb in zip(specs, fitted, strict=True)}


def binning_table(optb: OptimalBinning) -> pd.DataFrame:
    """Table des classes (effectifs, taux de défaut, WOE, IV), sans la ligne de total."""
    table = optb.binning_table.build()
    return table.iloc[:-1].reset_index(drop=True)


def information_value(optb: OptimalBinning) -> float:
    """IV totale de la variable."""
    optb.binning_table.build()
    return float(optb.binning_table.iv)


def woe(optb: OptimalBinning, x: np.ndarray) -> np.ndarray:
    """Transformation WOE (manquants et modalités inconnues : WOE de leur classe)."""
    return np.asarray(optb.transform(x, metric="woe"), dtype=float)


def bin_index(optb: OptimalBinning, x: np.ndarray) -> np.ndarray:
    """Indice de classe de chaque observation (y compris classes spéciale et manquante)."""
    return np.asarray(optb.transform(x, metric="indices"), dtype=int)


def psi(expected_idx: np.ndarray, actual_idx: np.ndarray) -> float:
    """Population Stability Index entre deux répartitions par classe.

    PSI = Σ (a - e) · ln(a / e), avec e et a les parts de chaque classe dans la
    population de référence et la population comparée. Seuils usuels : < 0,10
    stable, 0,10-0,25 à surveiller, > 0,25 instable.
    """
    labels = np.union1d(expected_idx, actual_idx)
    e = np.array([(expected_idx == k).mean() for k in labels]) + PSI_EPSILON
    a = np.array([(actual_idx == k).mean() for k in labels]) + PSI_EPSILON
    return float(np.sum((a - e) * np.log(a / e)))


def observed_trend(optb: OptimalBinning) -> str:
    """Sens observé du taux de défaut sur les classes ordinaires (hors manquant/spéciale).

    Sans objet pour une variable catégorielle : ses classes sont ordonnées par risque
    par construction, et la cohérence métier se vérifie sur la table des classes.
    """
    if optb.dtype == "categorical":
        return "n/a"
    table = binning_table(optb)
    regular = table[~table["Bin"].astype(str).isin(["Special", "Missing"])]
    rates = regular["Event rate"].to_numpy(dtype=float)
    if len(rates) < 2:
        return "flat"
    diffs = np.diff(rates)
    if np.all(diffs >= 0):
        return "ascending"
    if np.all(diffs <= 0):
        return "descending"
    return "non_monotonic"
