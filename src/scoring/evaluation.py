"""Évaluation complète (Phase 7) : discrimination, calibration, classes de risque, stabilité.

Le bloc **test** est utilisé ici pour la première et unique fois (Phase 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

from scoring.config import BinningParams
from scoring.features.binning import VariableSpec, fit_variable

# --- Courbes ---------------------------------------------------------------------


def roc_points(y: np.ndarray, pd_hat: np.ndarray) -> pd.DataFrame:
    """Courbe ROC : taux de faux positifs / taux de vrais positifs."""
    fpr, tpr, _ = roc_curve(y, pd_hat)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr})


def cap_points(y: np.ndarray, pd_hat: np.ndarray, n_points: int = 200) -> pd.DataFrame:
    """Courbe CAP (Cumulative Accuracy Profile).

    Part des défauts capturés quand on refuse les x % de demandes les plus risquées.
    Le ratio de précision (accuracy ratio) de la CAP est égal au Gini.
    """
    order = np.argsort(-pd_hat)
    captured = np.cumsum(y[order]) / y.sum()
    share = np.arange(1, len(y) + 1) / len(y)
    idx = np.unique(np.linspace(0, len(y) - 1, n_points).astype(int))
    return pd.DataFrame(
        {"population_share": np.r_[0, share[idx]], "defaults_captured": np.r_[0, captured[idx]]}
    )


# --- Calibration -----------------------------------------------------------------


def reliability_table(y: np.ndarray, pd_hat: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """PD moyenne prédite et taux observé par décile de PD."""
    edges = np.quantile(pd_hat, np.linspace(0, 1, n_bins + 1))
    groups = np.clip(np.searchsorted(edges[1:-1], pd_hat, side="right"), 0, n_bins - 1)
    df = pd.DataFrame({"g": groups, "y": y, "pd": pd_hat})
    out = df.groupby("g").agg(n=("y", "size"), defaults=("y", "sum"), mean_pd=("pd", "mean"))
    out["observed_rate"] = out["defaults"] / out["n"]
    return out.reset_index(drop=True)


def hosmer_lemeshow(y: np.ndarray, pd_hat: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Test de Hosmer-Lemeshow (déciles de PD, n_bins - 2 degrés de liberté).

    Avec des centaines de milliers d'observations, il rejette presque toujours
    l'hypothèse de bonne calibration, même pour des écarts négligeables. Il est
    rapporté, mais la décision s'appuie sur les tests par classe de risque.
    """
    table = reliability_table(y, pd_hat, n_bins)
    expected = table["mean_pd"] * table["n"]
    chi2 = float(
        (((table["defaults"] - expected) ** 2) / (expected * (1 - table["mean_pd"]))).sum()
    )
    dof = n_bins - 2
    return {"chi2": chi2, "dof": dof, "p_value": float(stats.chi2.sf(chi2, dof))}


# --- Classes de risque -------------------------------------------------------------


@dataclass(frozen=True)
class RatingScale:
    """Classes de risque définies par des bornes de score (classe 1 = meilleur risque)."""

    edges: np.ndarray  # bornes croissantes du score

    @property
    def n_grades(self) -> int:
        """Nombre de classes."""
        return len(self.edges) + 1

    def assign(self, score: np.ndarray) -> np.ndarray:
        """Classe de chaque score : 1 pour les scores les plus élevés."""
        return self.n_grades - np.searchsorted(self.edges, score, side="right")


def build_rating_scale(
    score: np.ndarray, y: np.ndarray, max_grades: int, min_share: float
) -> RatingScale:
    """Classes homogènes par binning optimal du score, sous contrainte de monotonie.

    Mêmes principes que le binning des variables : taux de défaut strictement
    monotone, effectif minimal par classe (stabilité des PD de classe).
    """
    params = BinningParams(
        min_bin_size=min_share,
        max_n_bins=max_grades,
        max_n_prebins=50,
        cat_cutoff=0.01,
        default_trend="descending",
    )
    optb = fit_variable(
        VariableSpec("score", "numerical", "descending"), score.astype(float), y, params
    )
    return RatingScale(np.asarray(optb.splits, dtype=float))


def grade_table(
    grades: np.ndarray, y: np.ndarray, pd_hat: np.ndarray, grade_pd: dict[int, float], alpha: float
) -> pd.DataFrame:
    """Effectifs, taux observé et test binomial par classe.

    ``grade_pd`` est la PD de la classe, fixée **avant** l'observation du bloc
    évalué (sur la validation). Le test binomial bilatéral vérifie que le nombre de
    défauts observés est compatible avec cette PD.
    """
    rows = []
    for g in sorted(grade_pd):
        mask = grades == g
        n, d = int(mask.sum()), int(y[mask].sum())
        p = grade_pd[g]
        test = stats.binomtest(d, n, p) if n else None
        rows.append(
            {
                "grade": g,
                "n": n,
                "share": n / len(y),
                "defaults": d,
                "observed_rate": d / n if n else np.nan,
                "grade_pd": p,
                "mean_model_pd": float(pd_hat[mask].mean()) if n else np.nan,
                "binomial_p_value": test.pvalue if test else np.nan,
                "rejected": bool(test and test.pvalue < alpha),
            }
        )
    out = pd.DataFrame(rows)
    out["monotone"] = out["observed_rate"].diff().fillna(1).gt(0)
    return out


# --- Segments et repondération -----------------------------------------------------


def segment_performance(
    y: np.ndarray, pd_hat: np.ndarray, segments: dict[str, np.ndarray], min_defaults: int = 50
) -> pd.DataFrame:
    """Gini, taux observé et PD moyenne par segment (Gini omis sous ``min_defaults`` défauts)."""
    rows = []
    for name, mask in segments.items():
        n, d = int(mask.sum()), int(y[mask].sum())
        ok = d >= min_defaults and d < n
        rows.append(
            {
                "segment": name,
                "n": n,
                "defaults": d,
                "observed_rate": d / n if n else np.nan,
                "mean_pd": float(pd_hat[mask].mean()) if n else np.nan,
                "gini": 2 * roc_auc_score(y[mask], pd_hat[mask]) - 1 if ok else np.nan,
            }
        )
    return pd.DataFrame(rows)


def weighted_performance(
    y: np.ndarray, pd_hat: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    """Performance attendue sur la nouvelle population (repondération, Phase 3 §4.2-B)."""
    auc = float(roc_auc_score(y, pd_hat, sample_weight=weights))
    w = weights / weights.sum()
    return {
        "gini": 2 * auc - 1,
        "weighted_observed_rate": float((w * y).sum()),
        "weighted_mean_pd": float((w * pd_hat).sum()),
        "ess": float(weights.sum() ** 2 / (weights**2).sum()),
    }
