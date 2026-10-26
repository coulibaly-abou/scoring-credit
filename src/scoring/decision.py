"""Stratégie de décision (Phase 8) : cut-off optimal, swap-set, reject inference.

Fonction de profit (cadrage §6) pour une demande acceptée, à un an :

    profit = (1 - défaut) · m · EAD  -  défaut · LGD · EAD,     EAD = facteur · AMT_CREDIT

Une demande refusée rapporte 0. Les demandes sont acceptées par PD croissante :
accepter une proportion a revient à fixer le cut-off au quantile a de la PD.
Le profit **réalisé** utilise les défauts observés du bloc évalué, le profit
**attendu** utilise les PD.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Economics:
    """Paramètres économiques d'un scénario."""

    lgd: float
    margin: float
    ead_factor: float = 1.0

    @property
    def break_even_pd(self) -> float:
        """PD au-delà de laquelle une demande a un profit attendu négatif."""
        return self.margin / (self.margin + self.lgd)


def profit_curve(
    pd_hat: np.ndarray,
    y: np.ndarray,
    amount: np.ndarray,
    eco: Economics,
    score: np.ndarray | None = None,
    n_points: int = 201,
) -> pd.DataFrame:
    """Profit réalisé, profit attendu et taux de défaut des acceptés par taux d'acceptation."""
    order = np.argsort(pd_hat, kind="stable")
    p, d, ead = pd_hat[order], y[order], eco.ead_factor * amount[order]
    realised = np.cumsum((1 - d) * eco.margin * ead - d * eco.lgd * ead)
    expected = np.cumsum((1 - p) * eco.margin * ead - p * eco.lgd * ead)
    defaults = np.cumsum(d)
    n = len(p)
    counts = np.unique(np.linspace(0, n, n_points).round().astype(int))
    rows = []
    for k in counts:
        rows.append(
            {
                "acceptance_rate": k / n,
                "n_accepted": int(k),
                "cutoff_pd": float(p[k - 1]) if k else 0.0,
                "cutoff_score": float(score[order][k - 1]) if (k and score is not None) else np.nan,
                "realised_profit": float(realised[k - 1]) if k else 0.0,
                "expected_profit": float(expected[k - 1]) if k else 0.0,
                "bad_rate_accepted": float(defaults[k - 1] / k) if k else 0.0,
            }
        )
    return pd.DataFrame(rows)


def optimal_cutoff(
    curve: pd.DataFrame, min_acceptance: float = 0.0, column: str = "realised_profit"
) -> pd.Series:
    """Point de profit maximal sous contrainte de taux d'acceptation minimal."""
    eligible = curve[curve["acceptance_rate"] >= min_acceptance - 1e-12]
    return eligible.loc[eligible[column].idxmax()]


def swap_set(accept_new: np.ndarray, accept_old: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Tableau 2 x 2 des décisions ancien / nouveau modèle, avec taux de défaut par case.

    *Swap-in* : refusés par l'ancien, acceptés par le nouveau.
    *Swap-out* : acceptés par l'ancien, refusés par le nouveau.
    Un bon nouveau modèle fait sortir plus de défauts qu'il n'en fait entrer.
    """
    rows = []
    for label, mask in {
        "accepté par les deux": accept_new & accept_old,
        "swap-in (nouveau seul)": accept_new & ~accept_old,
        "swap-out (ancien seul)": ~accept_new & accept_old,
        "refusé par les deux": ~accept_new & ~accept_old,
    }.items():
        n = int(mask.sum())
        rows.append(
            {
                "cell": label,
                "n": n,
                "share": n / len(y),
                "defaults": int(y[mask].sum()),
                "bad_rate": float(y[mask].mean()) if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def accept_top(pd_hat: np.ndarray, rate: float) -> np.ndarray:
    """Masque des ``rate`` x 100 % de demandes les moins risquées."""
    k = round(rate * len(pd_hat))
    accepted = np.zeros(len(pd_hat), dtype=bool)
    accepted[np.argsort(pd_hat, kind="stable")[:k]] = True
    return accepted
