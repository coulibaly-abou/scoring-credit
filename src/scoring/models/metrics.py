"""Métriques de discrimination et de calibration, communes à tous les modèles."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def ks_statistic(y: np.ndarray, pd_hat: np.ndarray) -> float:
    """Statistique de Kolmogorov-Smirnov.

    Écart maximal entre les répartitions cumulées des PD des défauts et des non-défauts.
    """
    order = np.argsort(pd_hat)
    y_sorted = y[order]
    cum_bad = np.cumsum(y_sorted) / max(y_sorted.sum(), 1)
    cum_good = np.cumsum(1 - y_sorted) / max((1 - y_sorted).sum(), 1)
    return float(np.max(np.abs(cum_bad - cum_good)))


def discrimination(y: np.ndarray, pd_hat: np.ndarray) -> dict[str, float]:
    """AUC, Gini (= 2·AUC - 1) et KS."""
    auc = float(roc_auc_score(y, pd_hat))
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_statistic(y, pd_hat)}


def calibration_metrics(y: np.ndarray, pd_hat: np.ndarray) -> dict[str, float]:
    """Brier, Brier Skill Score, log-loss et ratio PD moyenne / taux observé.

    Le Brier Skill Score compare le Brier à celui d'une prédiction constante au
    taux moyen (1 = parfait, 0 = pas mieux que la moyenne).
    """
    p = np.clip(pd_hat, 1e-6, 1 - 1e-6)
    base = y.mean()
    brier = float(brier_score_loss(y, p))
    brier_ref = float(base * (1 - base))
    return {
        "brier": brier,
        "brier_skill": 1 - brier / brier_ref,
        "log_loss": float(log_loss(y, p)),
        "mean_pd": float(p.mean()),
        "observed_rate": float(base),
        "pd_to_observed": float(p.mean() / base),
    }


def all_metrics(y: np.ndarray, pd_hat: np.ndarray) -> dict[str, float]:
    """Discrimination et calibration réunies."""
    return {**discrimination(y, pd_hat), **calibration_metrics(y, pd_hat)}
