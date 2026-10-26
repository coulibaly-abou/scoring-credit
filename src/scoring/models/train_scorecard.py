"""Orchestration de la Phase 5 : ajustement, contrôle, calibration et grille de points.

Discipline des blocs (Phase 3) :
  - train : coefficients (binnings déjà ajustés sur ce même bloc en Phase 4) ;
  - validation : choix et ajustement de la calibration, comparaison à la baseline ;
  - test : **non utilisé ici** (Phase 7).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import polars as pl

from scoring.config import Config
from scoring.models.calibration import align_to_central_tendency, compare_calibrators
from scoring.models.legacy import make_legacy_model, to_pandas
from scoring.models.metrics import all_metrics
from scoring.models.scorecard import ScorecardModel

logger = logging.getLogger(__name__)


def load_block(cfg: Config, split: str) -> pl.DataFrame:
    """Un bloc du découpage de la Phase 3 (``train``, ``validation`` ou ``test``)."""
    features = pl.read_parquet(cfg.paths.processed / "features_train.parquet")
    splits = pl.read_parquet(cfg.paths.processed / "splits.parquet")
    return (
        features.join(splits.select("SK_ID_CURR", "split"), on="SK_ID_CURR")
        .filter(pl.col("split") == split)
        .drop("split")
        .sort("SK_ID_CURR")
    )


def run_scorecard(cfg: Config, selection: str = "selection") -> dict[str, Any]:
    """Construit la scorecard champion et écrit ``reports/scorecard`` et ``artifacts/scorecard.joblib``.

    Args:
        cfg: configuration.
        selection: variante de sélection de la Phase 4 (``selection`` ou ``selection_no_ext``).
    """
    sc = cfg.scorecard
    summary = json.loads((cfg.paths.reports / selection / "summary.json").read_text("utf-8"))
    features: list[str] = summary["selected"]
    binnings = joblib.load(cfg.root / summary["artifact"])
    train, valid = load_block(cfg, "train"), load_block(cfg, "validation")
    y_tr, y_va = train["TARGET"].to_numpy(), valid["TARGET"].to_numpy()

    model = ScorecardModel(
        features=features,
        binnings={f: binnings[f] for f in features},
        category_merges=cfg.features.category_merges,
        scaling=sc.scaling,
    ).fit(train, y_tr)
    assert model.inference is not None
    coefs = model.inference[model.inference["feature"] != "const"]
    wrong_sign = coefs.loc[coefs["coef"] >= 0, "feature"].tolist()
    not_significant = coefs.loc[coefs["p_value"] > sc.significance_level, "feature"].tolist()
    if wrong_sign:
        logger.warning("Signes contraires à la convention WOE : %s", wrong_sign)

    score_va = model.score(valid)
    calib_loss = compare_calibrators(
        score_va, y_va, sc.calibration.methods, sc.calibration.cv_folds, cfg.project.seed
    )
    best = min(calib_loss, key=lambda m: calib_loss[m])
    model.calibrate(valid, y_va, best)
    pd_va = model.predict_pd(valid)
    aligned, delta = align_to_central_tendency(pd_va, sc.central_tendency)

    legacy = make_legacy_model(sc.legacy_features, train).fit(
        to_pandas(train, sc.legacy_features), y_tr
    )
    pd_legacy = legacy.predict_proba(to_pandas(valid, sc.legacy_features))[:, 1]

    scores = model.score(train)
    metrics = {
        "train_raw": all_metrics(y_tr, model.raw_pd(train)),
        "validation_raw": all_metrics(y_va, model.raw_pd(valid)),
        "validation_calibrated": all_metrics(y_va, pd_va),
        "validation_legacy": all_metrics(y_va, pd_legacy),
    }
    platt_b = getattr(model.calibrator, "b", None)
    report = {
        "selection": selection,
        "features": features,
        "n_features": len(features),
        "wrong_sign": wrong_sign,
        "not_significant": not_significant,
        "calibration_log_loss_cv": calib_loss,
        "calibration_method": best,
        "effective_pdo": float(-np.log(2) / platt_b) if platt_b else None,
        "central_tendency": {
            "target": sc.central_tendency,
            "logit_shift": delta,
            "mean_pd_before": float(pd_va.mean()),
            "mean_pd_after": float(aligned.mean()),
        },
        "score_range_train": [float(scores.min()), float(scores.max())],
        "metrics": metrics,
    }

    out = cfg.paths.reports / (
        "scorecard" if selection == "selection" else f"scorecard_{selection}"
    )
    out.mkdir(parents=True, exist_ok=True)
    model.scorecard_table().to_csv(out / "scorecard_table.csv", index=False)
    model.inference.to_csv(out / "coefficients.csv", index=False)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    artifacts = cfg.root / "artifacts"
    artifacts.mkdir(exist_ok=True)
    joblib.dump(model, artifacts / f"{out.name}.joblib")
    joblib.dump(legacy, artifacts / "legacy.joblib")
    logger.info(
        "Scorecard %s : Gini validation %.4f (legacy %.4f), calibration %s",
        selection,
        metrics["validation_calibrated"]["gini"],
        metrics["validation_legacy"]["gini"],
        best,
    )
    return report
