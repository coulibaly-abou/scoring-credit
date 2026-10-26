"""Orchestration de la Phase 6 : optimisation, ajustement, calibration, comparaison au champion."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl

from scoring.config import Config
from scoring.features.binning import apply_category_merges
from scoring.features.select import NON_FEATURES, load_train
from scoring.models.calibration import compare_calibrators, make_calibrator
from scoring.models.challenger import (
    ChallengerModel,
    base_params,
    build_fold_datasets,
    categories_of,
    feature_importance,
    fit_final,
    monotone_constraints,
    tune,
)
from scoring.models.metrics import all_metrics, bootstrap_gini, score_psi
from scoring.models.train_scorecard import load_block

logger = logging.getLogger(__name__)

COLLECTION_ARTEFACT = "collection_artefact"


def challenger_features(
    cfg: Config, columns: list[str], allow: set[str] | None = None
) -> list[str]:
    """Colonnes candidates : mêmes exclusions a priori que le champion, sauf motifs autorisés."""
    allow = allow or set()
    return [
        c
        for c in columns
        if c not in (*NON_FEATURES, "cv_fold")
        and (cfg.features.exclusion_reason(c) is None or cfg.features.exclusion_reason(c) in allow)
    ]


def _make_model(cfg: Config, train: pl.DataFrame, features: list[str]) -> ChallengerModel:
    merged = apply_category_merges(train, cfg.features.category_merges)
    return ChallengerModel(
        features=features,
        categories=categories_of(merged, features),
        category_merges=cfg.features.category_merges,
        scaling=cfg.scorecard.scaling,
    )


def _calibrate(cfg: Config, model: ChallengerModel, valid: pl.DataFrame) -> dict[str, float]:
    y = valid["TARGET"].to_numpy()
    score = -model.margin(valid)
    losses = compare_calibrators(
        score,
        y,
        cfg.scorecard.calibration.methods,
        cfg.scorecard.calibration.cv_folds,
        cfg.project.seed,
    )
    best = min(losses, key=lambda m: losses[m])
    model.calibrator = make_calibrator(best).fit(score, y)  # type: ignore[arg-type]
    model.calibration_method = best
    return losses


def run_challenger(cfg: Config, n_trials: int | None = None) -> dict[str, Any]:
    """Construit le challenger, sa variante avec ``BUR_BB_*`` et la comparaison au champion."""
    cc, seed = cfg.challenger, cfg.project.seed
    train = load_train(cfg)
    valid = load_block(cfg, "validation")
    new_population = pl.read_parquet(cfg.paths.processed / "features_test.parquet")
    y_va = valid["TARGET"].to_numpy()

    features = challenger_features(cfg, train.columns)
    model = _make_model(cfg, train, features)
    constraints = monotone_constraints(features, cfg.features.trend_for, set(model.categories))
    fixed = base_params(cc, constraints, seed)
    folds = build_fold_datasets(model, train, train["cv_fold"].to_numpy())
    logger.info("%d variables, %d contraintes monotones", len(features), sum(map(abs, constraints)))

    study = tune(folds, fixed, cc, seed, n_trials or cc.n_trials)
    best_params = {**fixed, **study.best_params}
    iterations = study.best_trial.user_attrs["best_iterations"]
    num_rounds = int(np.mean(iterations) * cc.rounds_multiplier)
    fit_final(model, train, best_params, num_rounds)
    calib_losses = _calibrate(cfg, model, valid)

    champion = joblib.load(cfg.root / "artifacts" / "scorecard.joblib")
    pd_champion = champion.predict_pd(valid)
    pd_challenger = model.predict_pd(valid)

    # Variante P3-3 : mêmes hyperparamètres, avec les variables bureau_balance.
    features_bb = challenger_features(cfg, train.columns, allow={COLLECTION_ARTEFACT})
    model_bb = _make_model(cfg, train, features_bb)
    params_bb = {
        **best_params,
        "monotone_constraints": monotone_constraints(
            features_bb, cfg.features.trend_for, set(model_bb.categories)
        ),
    }
    fit_final(model_bb, train, params_bb, num_rounds)
    _calibrate(cfg, model_bb, valid)
    pd_bb = model_bb.predict_pd(valid)
    importance_bb = feature_importance(model_bb)

    def stability(m: Any) -> float:
        return score_psi(m.score(train), m.score(new_population))

    report = {
        "n_features": len(features),
        "n_monotone_constraints": int(sum(map(abs, constraints))),
        "best_cv_auc": study.best_value,
        "best_params": study.best_params,
        "best_iterations_per_fold": iterations,
        "num_rounds": num_rounds,
        "n_trials": len(study.trials),
        "n_pruned": sum(t.state.name == "PRUNED" for t in study.trials),
        "calibration_log_loss_cv": calib_losses,
        "calibration_method": model.calibration_method,
        "metrics_validation": {
            "challenger": all_metrics(y_va, pd_challenger),
            "champion": all_metrics(y_va, pd_champion),
            "challenger_with_bureau_balance": all_metrics(y_va, pd_bb),
        },
        "gini_ci_validation": {
            "challenger": bootstrap_gini(y_va, pd_challenger, seed=seed),
            "champion": bootstrap_gini(y_va, pd_champion, seed=seed),
            "challenger_minus_champion": bootstrap_gini(
                y_va, pd_challenger, seed=seed, pd_other=pd_champion
            ),
            "with_bb_minus_challenger": bootstrap_gini(
                y_va, pd_bb, seed=seed, pd_other=pd_challenger
            ),
        },
        "score_psi_new_population": {
            "challenger": stability(model),
            "champion": stability(champion),
            "challenger_with_bureau_balance": stability(model_bb),
        },
        "bureau_balance_gain_share": float(
            importance_bb.loc[
                importance_bb["feature"].str.startswith("BUR_BB_"), "gain_share"
            ].sum()
        ),
    }

    out = cfg.paths.reports / "challenger"
    out.mkdir(parents=True, exist_ok=True)
    feature_importance(model).to_csv(out / "importance.csv", index=False)
    study.trials_dataframe().to_csv(out / "optuna_trials.csv", index=False)
    pd.DataFrame({"feature": features, "monotone_constraint": constraints}).to_csv(
        out / "monotone_constraints.csv", index=False
    )
    (out / "report.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    joblib.dump(model, cfg.root / "artifacts" / "challenger.joblib")
    logger.info(
        "Challenger : Gini validation %.4f vs champion %.4f",
        report["metrics_validation"]["challenger"]["gini"],
        report["metrics_validation"]["champion"]["gini"],
    )
    return report
