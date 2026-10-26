"""Calibration de la PD à partir du score, et alignement sur une tendance centrale.

La PD est une fonction **du score affiché** (et non du logit brut) : un client
dont le score augmente voit toujours sa PD baisser, et deux clients de même score
ont la même PD. C'est une condition de cohérence et d'explicabilité de la décision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from scipy.optimize import brentq
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold


class Calibrator(Protocol):
    """Fonction score -> PD."""

    def predict(self, score: np.ndarray) -> np.ndarray:
        """PD calibrée pour chaque score."""
        ...


@dataclass
class PlattCalibrator:
    """PD = 1 / (1 + exp(-(a + b·score))) : deux paramètres, extrapolation lisse."""

    a: float = 0.0
    b: float = 0.0

    def fit(self, score: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        """Ajuste a et b par maximum de vraisemblance."""
        model = LogisticRegression(C=1e6, max_iter=1000).fit(score.reshape(-1, 1), y)
        self.a, self.b = float(model.intercept_[0]), float(model.coef_[0, 0])
        return self

    def predict(self, score: np.ndarray) -> np.ndarray:
        """PD calibrée."""
        return np.asarray(1 / (1 + np.exp(-(self.a + self.b * score))))


@dataclass
class IsotonicCalibrator:
    """Régression isotone décroissante : sans hypothèse de forme, mais en escalier.

    La PD est ensuite rendue strictement décroissante par une interpolation linéaire
    entre les paliers, pour qu'un point de score gagné réduise toujours la PD.
    """

    thresholds: np.ndarray | None = None
    values: np.ndarray | None = None

    def fit(self, score: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        """Ajuste la fonction en escalier puis en garde les nœuds."""
        iso = IsotonicRegression(increasing=False, out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
        iso.fit(score, y)
        self.thresholds, self.values = iso.X_thresholds_, iso.y_thresholds_
        return self

    def predict(self, score: np.ndarray) -> np.ndarray:
        """PD calibrée (interpolation linéaire entre nœuds, constante aux bords)."""
        assert self.thresholds is not None and self.values is not None
        return np.asarray(np.interp(score, self.thresholds, self.values))


CalibrationMethod = Literal["platt", "isotonic"]


def make_calibrator(method: CalibrationMethod) -> PlattCalibrator | IsotonicCalibrator:
    """Instancie une méthode de calibration."""
    return PlattCalibrator() if method == "platt" else IsotonicCalibrator()


def compare_calibrators(
    score: np.ndarray, y: np.ndarray, methods: list[CalibrationMethod], cv_folds: int, seed: int
) -> dict[str, float]:
    """Log-loss hors pli de chaque méthode, calculée **à l'intérieur** du bloc validation.

    Évaluer une calibration isotone sur les données qui l'ont ajustée la
    favoriserait mécaniquement (elle peut coller au bruit).
    """
    results: dict[str, float] = {}
    splitter = StratifiedKFold(cv_folds, shuffle=True, random_state=seed)
    for method in methods:
        oof = np.empty(len(y))
        for train_idx, valid_idx in splitter.split(score.reshape(-1, 1), y):
            calibrator = make_calibrator(method).fit(score[train_idx], y[train_idx])
            oof[valid_idx] = calibrator.predict(score[valid_idx])
        results[method] = float(log_loss(y, np.clip(oof, 1e-6, 1 - 1e-6)))
    return results


def align_to_central_tendency(pd_hat: np.ndarray, target_rate: float) -> tuple[np.ndarray, float]:
    """Décale les log-odds de toutes les PD d'un même δ pour que leur moyenne vaille ``target_rate``.

    Préserve l'ordre des clients (donc la discrimination) et les écarts relatifs de
    log-odds ; seul le niveau moyen change.

    Returns:
        PD alignées et décalage δ appliqué aux log-odds.
    """
    logit = np.log(np.clip(pd_hat, 1e-9, 1 - 1e-9) / (1 - np.clip(pd_hat, 1e-9, 1 - 1e-9)))

    def gap(delta: float) -> float:
        return float(np.mean(1 / (1 + np.exp(-(logit + delta)))) - target_rate)

    delta = float(brentq(gap, -10, 10))
    return 1 / (1 + np.exp(-(logit + delta))), delta
