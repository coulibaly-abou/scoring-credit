"""Expérience simulée de reject inference (Phase 8).

Le vrai problème : la base ne contient que des crédits **acceptés** par l'ancien
système, mais le modèle sera appliqué à **toutes** les demandes. On ne peut pas
mesurer le biais sur les vrais refusés (leur issue est inconnue). On le **simule** :

1. une politique historique fictive refuse les ``reject_rate`` x 100 % de demandes
   les plus risquées selon la baseline legacy ;
2. on « oublie » l'issue de ces refusés simulés ;
3. on compare, sur le bloc test **complet** (issue connue pour tous), les modèles
   entraînés avec ou sans correction.

Méthodes comparées :
  - **oracle** : apprend sur toutes les demandes (inatteignable en pratique) ;
  - **acceptés seuls** (known good / bad) : ce que l'on fait sans correction ;
  - **augmentation** : repondère les acceptés par 1 / P(acceptation | x) ;
  - **parcelling** : attribue aux refusés un taux de défaut égal à celui des
    acceptés de même tranche de score, multiplié par un facteur de prudence.

Limite de l'expérience : la politique simulée est connue et simple, alors qu'un
historique réel mêle règles, dérogations humaines et refus du client lui-même.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def _logit(X: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None) -> LogisticRegression:
    return LogisticRegression(C=1e4, max_iter=2000).fit(X, y, sample_weight=weight)


def parcelling_dataset(
    X_acc: np.ndarray,
    y_acc: np.ndarray,
    X_rej: np.ndarray,
    kgb: LogisticRegression,
    n_bands: int,
    inflation: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Acceptés + refusés dupliqués (défaut / non-défaut) pondérés par le taux de tranche gonflé."""
    p_acc = kgb.predict_proba(X_acc)[:, 1]
    p_rej = kgb.predict_proba(X_rej)[:, 1]
    edges = np.quantile(np.r_[p_acc, p_rej], np.linspace(0, 1, n_bands + 1)[1:-1])
    band_acc, band_rej = np.searchsorted(edges, p_acc), np.searchsorted(edges, p_rej)
    rate = np.array(
        [
            y_acc[band_acc == b].mean() if (band_acc == b).any() else p_rej[band_rej == b].mean()
            for b in range(n_bands)
        ]
    )
    r = np.clip(rate[band_rej] * inflation, 0, 1)
    X = np.vstack([X_acc, X_rej, X_rej])
    y = np.r_[y_acc, np.ones(len(X_rej)), np.zeros(len(X_rej))]
    w = np.r_[np.ones(len(X_acc)), r, 1 - r]
    return X, y, w


def run_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    legacy_pd_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    legacy_pd_test: np.ndarray,
    reject_rate: float = 0.2,
    n_bands: int = 10,
    inflations: tuple[float, ...] = (1.0, 1.5, 2.0),
) -> pd.DataFrame:
    """Compare les méthodes sur le bloc test complet et sur sa zone « refusée ».

    Returns:
        Une ligne par méthode : Gini global, Gini et ratio PD / observé dans la
        zone refusée simulée (là où le biais de sélection se concentre).
    """
    cut_train = np.quantile(legacy_pd_train, 1 - reject_rate)
    accepted = legacy_pd_train <= cut_train
    rejected_zone = legacy_pd_test > np.quantile(legacy_pd_train, 1 - reject_rate)
    X_acc, y_acc, X_rej = X_train[accepted], y_train[accepted], X_train[~accepted]

    models: dict[str, LogisticRegression] = {
        "oracle (toutes les issues)": _logit(X_train, y_train),
        "acceptés seuls": _logit(X_acc, y_acc),
    }
    p_accept = _logit(X_train, accepted.astype(int)).predict_proba(X_acc)[:, 1]
    weights = np.minimum(1 / np.clip(p_accept, 1e-3, 1), 20.0)
    models["augmentation (1/P(acceptation))"] = _logit(X_acc, y_acc, weights)
    kgb = models["acceptés seuls"]
    for k in inflations:
        X, y, w = parcelling_dataset(X_acc, y_acc, X_rej, kgb, n_bands, k)
        models[f"parcelling (facteur {k:g})"] = _logit(X, y, w)

    rows = []
    for name, model in models.items():
        p = model.predict_proba(X_test)[:, 1]
        z = rejected_zone
        rows.append(
            {
                "method": name,
                "gini_all": 2 * roc_auc_score(y_test, p) - 1,
                "gini_rejected_zone": 2 * roc_auc_score(y_test[z], p[z]) - 1,
                "observed_rate_rejected_zone": float(y_test[z].mean()),
                "mean_pd_rejected_zone": float(p[z].mean()),
                "pd_to_observed_rejected_zone": float(p[z].mean() / y_test[z].mean()),
                "pd_to_observed_all": float(p.mean() / y_test.mean()),
            }
        )
    return pd.DataFrame(rows)
