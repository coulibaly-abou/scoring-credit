"""Audit d'équité (Phase 9).

Attributs protégés audités : sexe (``CODE_GENDER``, exclu du modèle, D7) et classe
d'âge (âge non retenu par la sélection). Les mesures portent sur la **décision**
(acceptation au cut-off retenu), car c'est elle qui produit l'effet sur le client.

- **Disparate impact** : taux d'acceptation du groupe le moins favorisé / du plus
  favorisé. Règle des 4/5 (EEOC, reprise couramment en Europe comme repère) : < 0,8
  signale un effet défavorable à justifier.
- **Equal opportunity** : parmi les clients qui **n'ont pas fait défaut**, taux
  d'acceptation par groupe. Un écart signifie que de « bons » clients d'un groupe
  sont plus souvent refusés.
- **Calibration par groupe** : PD moyenne / taux observé par groupe. Un modèle peut
  avoir des taux d'acceptation différents parce que les risques diffèrent
  réellement : il est alors équitable au sens de la calibration, mais pas de la
  parité. Ces critères sont mathématiquement incompatibles quand les taux de base
  diffèrent ; l'arbitrage est documenté, pas caché.
- **Proxys** : capacité des variables du modèle à prédire l'attribut protégé.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict


def group_metrics(
    groups: np.ndarray, accepted: np.ndarray, y: np.ndarray, pd_hat: np.ndarray
) -> pd.DataFrame:
    """Taux d'acceptation, equal opportunity et calibration par groupe."""
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        good = m & (y == 0)
        rows.append(
            {
                "group": g,
                "n": int(m.sum()),
                "observed_rate": float(y[m].mean()),
                "mean_pd": float(pd_hat[m].mean()),
                "pd_to_observed": float(pd_hat[m].mean() / y[m].mean()),
                "acceptance_rate": float(accepted[m].mean()),
                "acceptance_rate_non_defaulters": float(accepted[good].mean()),
                "bad_rate_accepted": float(y[m & accepted].mean()),
            }
        )
    out = pd.DataFrame(rows).sort_values("group").reset_index(drop=True)
    out["disparate_impact"] = out["acceptance_rate"] / out["acceptance_rate"].max()
    out["equal_opportunity_gap"] = (
        out["acceptance_rate_non_defaulters"] - out["acceptance_rate_non_defaulters"].max()
    )
    return out


def proxy_strength(
    X: np.ndarray, features: list[str], protected: np.ndarray, seed: int
) -> pd.DataFrame:
    """AUC de prédiction d'un attribut protégé binaire, variable par variable et ensemble.

    AUC proche de 0,5 : la variable ne renseigne pas l'attribut. Plus elle s'en
    écarte, plus la variable peut le reconstituer (proxy).
    """
    rows = []
    for j, f in enumerate(features):
        auc = roc_auc_score(protected, X[:, j])
        rows.append({"feature": f, "proxy_auc": float(max(auc, 1 - auc))})
    combined = cross_val_predict(
        LogisticRegression(max_iter=1000), X, protected, cv=5, method="predict_proba"
    )[:, 1]
    rows.append(
        {
            "feature": "ENSEMBLE DES VARIABLES",
            "proxy_auc": float(roc_auc_score(protected, combined)),
        }
    )
    return pd.DataFrame(rows).sort_values("proxy_auc", ascending=False).reset_index(drop=True)
