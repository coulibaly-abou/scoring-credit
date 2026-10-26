"""Orchestration de la Phase 7 : évaluation finale sur le bloc test.

Le bloc test n'a servi à **aucune** décision antérieure (sélection, hyperparamètres,
calibration, classes). Les classes de risque sont construites sur le train et leurs
PD fixées sur la validation, avant toute lecture du test.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier

from scoring.config import Config
from scoring.evaluation import (
    build_rating_scale,
    cap_points,
    grade_table,
    hosmer_lemeshow,
    reliability_table,
    roc_points,
    segment_performance,
    weighted_performance,
)
from scoring.features.binning import apply_category_merges, bin_index, psi, to_array
from scoring.models.legacy import to_pandas
from scoring.models.metrics import all_metrics, bootstrap_gini, score_psi
from scoring.models.train_scorecard import load_block
from scoring.plots import curve_plot, grades_plot, reliability_plot
from scoring.validation import importance_weights, to_numeric_matrix

logger = logging.getLogger(__name__)


def load_models(cfg: Config) -> dict[str, Any]:
    """Charge les modèles entraînés aux Phases 5 et 6."""
    artifacts = cfg.root / "artifacts"
    return {
        "champion": joblib.load(artifacts / "scorecard.joblib"),
        "challenger": joblib.load(artifacts / "challenger.joblib"),
        "fallback": joblib.load(artifacts / "scorecard_selection_no_ext.joblib"),
        "legacy": joblib.load(artifacts / "legacy.joblib"),
    }


def predict(name: str, model: Any, df: pl.DataFrame, cfg: Config) -> np.ndarray:
    """PD d'un modèle (la baseline legacy est un pipeline scikit-learn)."""
    if name == "legacy":
        features = cfg.scorecard.legacy_features
        return np.asarray(model.predict_proba(to_pandas(df, features))[:, 1])
    return np.asarray(model.predict_pd(df))


def segments_of(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Segments de robustesse (Phase 3 §4.2-C)."""
    age = df["APP_AGE_YEARS"].to_numpy()
    annuity_credit = df["APP_ANNUITY_CREDIT"].to_numpy()
    q1, q3 = np.nanquantile(annuity_credit, [0.25, 0.75])

    def col(column: str, value: str) -> np.ndarray:
        return np.asarray((df[column] == value).fill_null(False).to_numpy())

    return {
        "Tous": np.ones(df.height, dtype=bool),
        "Prêts classiques (cash)": col("NAME_CONTRACT_TYPE", "Cash loans"),
        "Revolving": col("NAME_CONTRACT_TYPE", "Revolving loans"),
        "Sans historique bureau": (df["BUR_N_CREDITS"] == 0).to_numpy(),
        "Nouveau client Home Credit": (df["PREV_N"] == 0).to_numpy(),
        "Retraités": col("NAME_INCOME_TYPE", "Pensioner"),
        "Salariés": col("NAME_INCOME_TYPE", "Working"),
        "Moins de 30 ans": age < 30,
        "30-50 ans": (age >= 30) & (age < 50),
        "50 ans et plus": age >= 50,
        "Femmes": col("CODE_GENDER", "F"),
        "Hommes": col("CODE_GENDER", "M"),
        "Annuité/crédit Q1 (crédits longs)": annuity_credit <= q1,
        "Annuité/crédit Q4 (crédits courts)": annuity_credit >= q3,
        "Sans EXT_SOURCE_1": df["EXT_SOURCE_1"].is_null().to_numpy(),
    }


def shift_weights(
    cfg: Config, train: pl.DataFrame, test: pl.DataFrame, new: pl.DataFrame
) -> np.ndarray:
    """Poids rapprochant le bloc test de ``application_test`` (validation adversariale).

    Le classifieur apprend train vs nouvelle population, puis note le bloc test,
    qu'il n'a jamais vu : pas de surapprentissage des poids sur les lignes évaluées.
    """
    columns = [c for c in new.columns if c != "SK_ID_CURR"]
    both = pl.concat([train.select(columns), new.select(columns), test.select(columns)])
    X = to_numeric_matrix(both, columns)
    n_tr, n_new = train.height, new.height
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=cfg.project.seed)
    clf.fit(X[: n_tr + n_new], np.r_[np.zeros(n_tr), np.ones(n_new)])
    p = clf.predict_proba(X[n_tr + n_new :])[:, 1]
    return importance_weights(p)


def variable_psi(model: Any, train: pl.DataFrame, new: pl.DataFrame) -> pd.DataFrame:
    """PSI de chaque variable du champion (répartition par classe), train vs nouvelle population."""
    tr = apply_category_merges(train, model.category_merges)
    nw = apply_category_merges(new, model.category_merges)
    rows = [
        {
            "feature": f,
            "psi_new_population": psi(
                bin_index(model.binnings[f], to_array(tr[f])),
                bin_index(model.binnings[f], to_array(nw[f])),
            ),
        }
        for f in model.features
    ]
    return pd.DataFrame(rows).sort_values("psi_new_population", ascending=False)


def run_evaluation(cfg: Config) -> dict[str, Any]:
    """Évaluation finale ; écrit ``reports/evaluation``."""
    ec, seed = cfg.evaluation, cfg.project.seed
    train, valid, test = (load_block(cfg, s) for s in ("train", "validation", "test"))
    new = pl.read_parquet(cfg.paths.processed / "features_test.parquet")
    y_te, y_tr = test["TARGET"].to_numpy(), train["TARGET"].to_numpy()
    models = load_models(cfg)
    pd_test = {n: predict(n, m, test, cfg) for n, m in models.items()}

    discrimination = {}
    for name, p in pd_test.items():
        discrimination[name] = {
            **all_metrics(y_te, p),
            "gini_ci": bootstrap_gini(y_te, p, ec.n_bootstrap, seed),
            "hosmer_lemeshow": hosmer_lemeshow(y_te, p),
        }
    comparisons = {
        "challenger_minus_champion": bootstrap_gini(
            y_te, pd_test["challenger"], ec.n_bootstrap, seed, pd_test["champion"]
        ),
        "champion_minus_legacy": bootstrap_gini(
            y_te, pd_test["champion"], ec.n_bootstrap, seed, pd_test["legacy"]
        ),
        "champion_minus_fallback": bootstrap_gini(
            y_te, pd_test["champion"], ec.n_bootstrap, seed, pd_test["fallback"]
        ),
    }

    # Classes de risque : bornes sur le train, PD de classe sur la validation, test ensuite.
    grades_report = {}
    out = cfg.paths.reports / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("champion", "challenger"):
        model = models[name]
        scale = build_rating_scale(
            model.score(train), y_tr, ec.rating.max_grades, ec.rating.min_share
        )
        g_va = scale.assign(model.score(valid))
        pd_va = model.predict_pd(valid)
        grade_pd = {g: float(pd_va[g_va == g].mean()) for g in range(1, scale.n_grades + 1)}
        table = grade_table(
            scale.assign(model.score(test)), y_te, pd_test[name], grade_pd, ec.binomial_alpha
        )
        table.to_csv(out / f"grades_{name}.csv", index=False)
        grades_report[name] = {
            "score_edges": scale.edges.tolist(),
            "n_grades": scale.n_grades,
            "monotone": bool(table["monotone"].all()),
            "n_rejected_binomial": int(table["rejected"].sum()),
        }
        if name == "champion":
            grades_plot(table, out / "figures" / "grades_champion.png")

    # Stabilité.
    stability = {
        name: {
            "score_psi_train_vs_test": score_psi(
                models[name].score(train), models[name].score(test)
            ),
            "score_psi_train_vs_new_population": score_psi(
                models[name].score(train), models[name].score(new)
            ),
        }
        for name in ("champion", "challenger", "fallback")
    }
    var_psi = variable_psi(models["champion"], train, new)
    var_psi.to_csv(out / "variable_psi_champion.csv", index=False)

    segments = segments_of(test)
    seg_tables = []
    for name in ("champion", "challenger"):
        seg = segment_performance(y_te, pd_test[name], segments, ec.min_segment_defaults)
        seg_tables.append(seg.assign(model=name))
    pd.concat(seg_tables).to_csv(out / "segments.csv", index=False)

    weights = shift_weights(cfg, train, test, new)
    weighted = {
        n: weighted_performance(y_te, pd_test[n], weights)
        for n in ("champion", "challenger", "legacy")
    }

    # Figures et tables associées.
    rocs = {n: roc_points(y_te, pd_test[n]) for n in ("champion", "challenger", "legacy")}
    caps = {n: cap_points(y_te, pd_test[n]) for n in ("champion", "challenger", "legacy")}
    ginis = {n: float(discrimination[n]["gini"]) for n in rocs}  # type: ignore[arg-type]
    aucs = {n: float(discrimination[n]["auc"]) for n in rocs}  # type: ignore[arg-type]
    figures = out / "figures"
    curve_plot(
        rocs,
        "fpr",
        "tpr",
        "Courbe ROC (bloc test)",
        "Taux de faux positifs",
        "Taux de vrais positifs",
        aucs,
        "AUC",
        figures / "roc.png",
    )
    curve_plot(
        caps,
        "population_share",
        "defaults_captured",
        "Courbe CAP (bloc test)",
        "Part des demandes refusées (les plus risquées d'abord)",
        "Part des défauts évités",
        ginis,
        "Gini",
        figures / "cap.png",
    )
    reliab = {n: reliability_table(y_te, pd_test[n]) for n in ("champion", "challenger", "legacy")}
    reliability_plot(reliab, figures / "reliability.png")
    for n, t in reliab.items():
        t.to_csv(out / f"reliability_{n}.csv", index=False)

    report = {
        "n_test": int(test.height),
        "test_default_rate": float(y_te.mean()),
        "discrimination_calibration": discrimination,
        "paired_comparisons": comparisons,
        "rating_grades": grades_report,
        "stability": stability,
        "max_variable_psi_champion": float(var_psi["psi_new_population"].max()),
        "reweighted_to_new_population": weighted,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    logger.info("Évaluation écrite dans %s", out)
    return report
