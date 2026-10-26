"""Scorecard logistique sur WOE : coefficients, grille de points, score et PD.

Convention WOE d'optbinning : WOE = ln(% non-défauts / % défauts). Une classe
peu risquée a une WOE positive. Le modèle s'écrit

    logit(PD) = α + Σ β_j · WOE_j       avec β_j < 0 attendu pour toutes les variables

et le score, croissant avec la qualité du client :

    score = offset + factor · ln(cote bons/mauvais) = offset - factor · logit(PD)
    factor = PDO / ln 2,     offset = base_score - factor · ln(base_odds)

Chaque attribut (classe j d'une variable) reçoit un nombre **entier** de points :

    points_j = round( -factor · (β_j · WOE_j + α / k) + offset / k )

où k est le nombre de variables. Le score affiché est la somme des points ; la PD
est calibrée sur ce score (``scoring.models.calibration``), si bien que la grille
publiée suffit à reproduire la décision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm

from scoring.config import ScalingConfig
from scoring.features.binning import apply_category_merges, bin_index, binning_table, to_array, woe
from scoring.models.calibration import IsotonicCalibrator, PlattCalibrator


@dataclass
class ScorecardModel:
    """Scorecard complète : binnings, coefficients, grille de points, calibration."""

    features: list[str]
    binnings: dict[str, Any]
    category_merges: dict[str, dict[str, str]]
    scaling: ScalingConfig
    intercept: float = 0.0
    coefficients: dict[str, float] = field(default_factory=dict)
    inference: pd.DataFrame | None = None
    calibrator: PlattCalibrator | IsotonicCalibrator | None = None
    calibration_method: str | None = None

    # --- Transformations ---------------------------------------------------------

    def _prepare(self, df: pl.DataFrame) -> pl.DataFrame:
        return apply_category_merges(df, self.category_merges)

    def woe_matrix(self, df: pl.DataFrame) -> np.ndarray:
        """Matrice WOE (n x k) dans l'ordre de ``features``."""
        prepared = self._prepare(df)
        return np.asarray(
            np.column_stack([woe(self.binnings[f], to_array(prepared[f])) for f in self.features])
        )

    @property
    def factor(self) -> float:
        """Points par unité de log-cote."""
        return float(self.scaling.pdo / np.log(2))

    @property
    def offset(self) -> float:
        """Score correspondant à une log-cote nulle."""
        return float(self.scaling.base_score - self.factor * np.log(self.scaling.base_odds))

    # --- Ajustement ---------------------------------------------------------------

    def fit(self, df: pl.DataFrame, y: np.ndarray) -> ScorecardModel:
        """Régression logistique non pénalisée (maximum de vraisemblance) sur WOE.

        Statsmodels plutôt que scikit-learn : erreurs-types, p-values et intervalles
        de confiance sont exigés par la validation pour justifier chaque variable.
        """
        X = sm.add_constant(self.woe_matrix(df), has_constant="add")
        result = sm.Logit(y, X).fit(disp=False, maxiter=200)
        params = np.asarray(result.params)
        self.intercept = float(params[0])
        self.coefficients = dict(zip(self.features, params[1:].tolist(), strict=True))
        ci = np.asarray(result.conf_int())
        self.inference = pd.DataFrame(
            {
                "feature": ["const", *self.features],
                "coef": params,
                "std_err": np.asarray(result.bse),
                "z": np.asarray(result.tvalues),
                "p_value": np.asarray(result.pvalues),
                "ci_low": ci[:, 0],
                "ci_high": ci[:, 1],
            }
        )
        return self

    # --- Grille de points ------------------------------------------------------------

    def _attribute_points(self, feature: str, woe_values: np.ndarray) -> np.ndarray:
        k = len(self.features)
        beta = self.coefficients[feature]
        raw = -self.factor * (beta * woe_values + self.intercept / k) + self.offset / k
        return np.round(raw)

    def points_matrix(self, df: pl.DataFrame) -> np.ndarray:
        """Points de chaque client pour chaque variable (n x k) : base des motifs de refus."""
        W = self.woe_matrix(df)
        return np.column_stack(
            [self._attribute_points(f, W[:, j]) for j, f in enumerate(self.features)]
        )

    def score(self, df: pl.DataFrame) -> np.ndarray:
        """Score total (somme des points entiers)."""
        return np.asarray(self.points_matrix(df).sum(axis=1))

    def predict_pd(self, df: pl.DataFrame) -> np.ndarray:
        """PD calibrée sur le score."""
        if self.calibrator is None:
            raise RuntimeError(
                "Scorecard non calibrée : appeler calibrate() sur le bloc validation."
            )
        return np.asarray(self.calibrator.predict(self.score(df)))

    def raw_pd(self, df: pl.DataFrame) -> np.ndarray:
        """PD issue directement du logit (avant arrondi des points et calibration)."""
        logit = self.intercept + self.woe_matrix(df) @ np.array(
            [self.coefficients[f] for f in self.features]
        )
        return np.asarray(1 / (1 + np.exp(-logit)))

    def calibrate(self, df: pl.DataFrame, y: np.ndarray, method: str) -> ScorecardModel:
        """Ajuste la fonction score -> PD sur des données non vues à l'apprentissage."""
        calibrator: PlattCalibrator | IsotonicCalibrator = (
            PlattCalibrator() if method == "platt" else IsotonicCalibrator()
        )
        self.calibrator = calibrator.fit(self.score(df), y)
        self.calibration_method = method
        return self

    def scorecard_table(self) -> pd.DataFrame:
        """Grille complète : variable, classe, effectif, taux de défaut, WOE, coefficient, points."""
        rows = []
        for f in self.features:
            table = binning_table(self.binnings[f])
            table = table[table["Count"] > 0].copy()
            table["Bin"] = table["Bin"].map(_format_bin)
            table["feature"] = f
            table["coef"] = self.coefficients[f]
            table["points"] = self._attribute_points(f, table["WoE"].to_numpy(dtype=float))
            rows.append(
                table[
                    ["feature", "Bin", "Count", "Count (%)", "Event rate", "WoE", "coef", "points"]
                ]
            )
        return pd.concat(rows, ignore_index=True).rename(
            columns={
                "Bin": "bin",
                "Count": "n",
                "Count (%)": "share",
                "Event rate": "bad_rate",
                "WoE": "woe",
            }
        )

    def bin_labels(self, df: pl.DataFrame) -> np.ndarray:
        """Indice de classe de chaque client pour chaque variable (n x k)."""
        prepared = self._prepare(df)
        return np.column_stack(
            [bin_index(self.binnings[f], to_array(prepared[f])) for f in self.features]
        )


def _format_bin(value: Any) -> str:
    """Libellé lisible d'une classe (liste de modalités ou intervalle)."""
    if isinstance(value, (list, tuple, np.ndarray)) or hasattr(value, "tolist"):
        try:
            return ", ".join(map(str, list(value)))
        except TypeError:
            return str(value)
    return str(value)
