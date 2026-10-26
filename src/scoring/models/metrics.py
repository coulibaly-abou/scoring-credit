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


def bootstrap_gini(
    y: np.ndarray,
    pd_hat: np.ndarray,
    n_boot: int = 500,
    seed: int = 0,
    pd_other: np.ndarray | None = None,
) -> dict[str, float]:
    """Intervalle de confiance bootstrap (percentiles 2,5 / 97,5) du Gini.

    Avec ``pd_other``, bootstrap **apparié** de l'écart Gini(pd_hat) - Gini(pd_other) :
    les deux modèles sont évalués sur les mêmes rééchantillons, ce qui neutralise la
    variabilité commune et donne un test bien plus puissant que la comparaison de
    deux intervalles séparés.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        g = 2 * roc_auc_score(y[idx], pd_hat[idx]) - 1
        if pd_other is not None:
            g -= 2 * roc_auc_score(y[idx], pd_other[idx]) - 1
        stats[b] = g
    point = 2 * roc_auc_score(y, pd_hat) - 1
    if pd_other is not None:
        point -= 2 * roc_auc_score(y, pd_other) - 1
    low, high = np.percentile(stats, [2.5, 97.5])
    return {
        "estimate": float(point),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value_le_0": float((stats <= 0).mean()),
    }


def score_psi(reference: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """PSI d'un score continu, sur les déciles de la population de référence."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)[1:-1]))
    ref = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=len(edges) + 1)
    act = np.bincount(np.searchsorted(edges, actual, side="right"), minlength=len(edges) + 1)
    e = ref / ref.sum() + 1e-4
    a = act / act.sum() + 1e-4
    return float(np.sum((a - e) * np.log(a / e)))
