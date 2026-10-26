"""Sélection des variables de la scorecard (sur le seul bloc train).

Entonnoir, chaque étape étant tracée avec son motif :

1. **Univarié** : IV minimale (pouvoir prédictif), IV suspecte (revue anti-fuite),
   stabilité de l'IV entre plis de CV, stabilité de la répartition par classe sur
   la nouvelle population (``application_test``, Phase 3).
2. **Redondance** : corrélation entre WOE au-delà du seuil : on garde l'IV la plus forte.
3. **Multivarié** : sélection pas à pas ascendante, en validation croisée sur des WOE
   réapprises dans chaque pli. Une variable n'entre que si elle améliore l'AUC
   moyenne hors pli, ne retourne pas le signe d'une autre variable et maintient un
   VIF acceptable.

Pourquoi un pas à pas en CV plutôt que les p-values d'une régression ? Avec 184 k
observations, presque toute variable est « significative » : la p-value ne trie
plus rien. Le gain d'AUC hors pli mesure ce qui compte pour la décision.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from scoring.config import SelectionParams

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FoldData:
    """Matrices WOE d'un pli (binning réappris sur la partie apprentissage du pli)."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_valid: np.ndarray
    y_valid: np.ndarray


@dataclass
class StepwiseResult:
    """Historique de la sélection pas à pas."""

    selected: list[str] = field(default_factory=list)
    steps: list[dict[str, object]] = field(default_factory=list)


def univariate_filter(
    report: pl.DataFrame, params: SelectionParams, min_bin_size: float = 0.0
) -> pl.DataFrame:
    """Ajoute la colonne ``reason`` (``None`` = variable retenue) selon les seuils.

    Le premier motif rencontré est retenu, dans l'ordre : statut du solveur, classe
    trop petite, IV trop faible, IV suspecte, IV instable entre plis, dérive sur la
    nouvelle population.
    """
    tolerance = 0.999  # arrondis du solveur
    return report.with_columns(
        pl.when(pl.col("status") != "OPTIMAL")
        .then(pl.lit("binning_not_optimal"))
        .when(pl.col("min_bin_share") < min_bin_size * tolerance)
        .then(pl.lit("bin_below_min_size"))
        .when(pl.col("iv") < params.iv_min)
        .then(pl.lit("iv_too_low"))
        .when(pl.col("iv") >= params.iv_suspect)
        .then(pl.lit("iv_suspect_leakage"))
        .when(pl.col("iv_fold_cv") > params.iv_fold_cv_max)
        .then(pl.lit("iv_unstable_across_folds"))
        .when(pl.col("psi_new_population") > params.psi_new_population_max)
        .then(pl.lit("unstable_on_new_population"))
        .otherwise(None)
        .alias("reason")
    )


def prune_correlated(
    woe: dict[str, np.ndarray], iv: dict[str, float], corr_max: float
) -> tuple[list[str], dict[str, str]]:
    """Élimine les variables redondantes, par IV décroissante.

    Returns:
        Les variables gardées, et pour chaque variable écartée la variable plus
        informative qui la rend redondante.
    """
    kept: list[str] = []
    dropped: dict[str, str] = {}
    for name in sorted(woe, key=lambda n: -iv[n]):
        x = woe[name]
        for other in kept:
            rho = float(np.corrcoef(x, woe[other])[0, 1])
            if abs(rho) > corr_max:
                dropped[name] = f"{other} (rho={rho:.2f})"
                break
        else:
            kept.append(name)
    return kept, dropped


def variance_inflation(X: np.ndarray) -> np.ndarray:
    """VIF de chaque colonne : 1 / (1 - R²) de sa régression sur les autres."""
    n_cols = X.shape[1]
    if n_cols == 1:
        return np.ones(1)
    vifs = np.empty(n_cols)
    Xc = X - X.mean(axis=0)
    for j in range(n_cols):
        others = np.delete(Xc, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, Xc[:, j], rcond=None)
        resid = Xc[:, j] - others @ beta
        r2 = 1 - resid.var() / max(Xc[:, j].var(), 1e-12)
        vifs[j] = 1 / max(1 - r2, 1e-12)
    return vifs


def _fit_logit(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    # Pénalisation très faible : sur WOE, la régression doit rester interprétable
    # (coefficients proches de l'estimateur du maximum de vraisemblance).
    return LogisticRegression(C=1e4, max_iter=1000).fit(X, y)


def _evaluate(
    folds: list[FoldData], cols: list[int], expected_sign: np.ndarray
) -> tuple[float, bool]:
    """AUC moyenne hors pli et cohérence des signes dans **tous** les plis."""
    aucs, signs_ok = [], True
    for fold in folds:
        model = _fit_logit(fold.X_train[:, cols], fold.y_train)
        aucs.append(roc_auc_score(fold.y_valid, model.predict_proba(fold.X_valid[:, cols])[:, 1]))
        signs_ok &= bool(np.all(np.sign(model.coef_[0]) == expected_sign[cols]))
    return float(np.mean(aucs)), signs_ok


def forward_stepwise(
    folds: list[FoldData],
    names: list[str],
    X_full: np.ndarray,
    params: SelectionParams,
    n_jobs: int = -1,
) -> StepwiseResult:
    """Sélection pas à pas ascendante en CV.

    Args:
        folds: matrices WOE par pli (colonnes dans l'ordre de ``names``).
        names: variables candidates.
        X_full: WOE du train complet, pour le VIF.
        params: seuils (gain minimal, VIF maximal, nombre maximal de variables).
        n_jobs: processus parallèles pour évaluer les candidates.

    Le signe attendu de chaque variable est celui de sa régression univariée :
    une variable dont le coefficient change de signe en présence des autres est
    victime de colinéarité, et sa contribution serait ininterprétable.
    """
    y0 = folds[0].y_train
    expected_sign = np.array(
        [np.sign(_fit_logit(folds[0].X_train[:, [j]], y0).coef_[0, 0]) for j in range(len(names))]
    )
    result = StepwiseResult()
    chosen: list[int] = []
    best_auc = 0.5
    while len(chosen) < min(params.max_features, len(names)):
        candidates = [j for j in range(len(names)) if j not in chosen]
        scores = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate)(folds, [*chosen, j], expected_sign) for j in candidates
        )
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda c: -c[1][0])
        accepted = None
        for j, (auc, signs_ok) in ranked:
            if not signs_ok:
                continue
            vif = float(variance_inflation(X_full[:, [*chosen, j]]).max())
            if vif > params.vif_max:
                continue
            accepted = (j, auc, vif)
            break
        if accepted is None or accepted[1] - best_auc < params.min_auc_gain:
            break
        j, auc, vif = accepted
        chosen.append(j)
        result.steps.append(
            {
                "step": len(chosen),
                "feature": names[j],
                "cv_auc": auc,
                "gain": auc - best_auc,
                "max_vif": vif,
            }
        )
        logger.info(
            "Étape %d : + %s (AUC CV %.4f, +%.4f)", len(chosen), names[j], auc, auc - best_auc
        )
        best_auc = auc
    result.selected = [names[j] for j in chosen]
    return result
