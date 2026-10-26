"""Monitoring post-déploiement : dérive (sans cible) et backtesting (avec défauts observés).

Deux temporalités :
  - **dérive**, mensuelle, dès le premier mois : la population, les variables et le
    score bougent-ils ? Aucune cible n'est nécessaire ;
  - **backtesting**, dès que les défauts à 12 mois d'une cohorte sont connus : le
    modèle discrimine-t-il encore, ses PD sont-elles encore justes ?

Chaque indicateur reçoit un statut ``vert`` / ``orange`` / ``rouge`` selon
``configs/monitoring.yaml``, puis une recommandation globale : rien, analyse,
recalibrage ou refonte.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
import yaml

from scoring.evaluation import grade_table
from scoring.features.binning import apply_category_merges, bin_index, psi, to_array
from scoring.models.metrics import discrimination, score_psi

GREEN, AMBER, RED = "vert", "orange", "rouge"
_RANK = {GREEN: 0, AMBER: 1, RED: 2}


def status_upper(value: float, thresholds: dict[str, float]) -> str:
    """Statut d'un indicateur dont les grandes valeurs sont mauvaises."""
    if value >= thresholds["red"]:
        return RED
    return AMBER if value >= thresholds["amber"] else GREEN


def status_band(value: float, thresholds: dict[str, list[float]]) -> str:
    """Statut d'un indicateur qui doit rester dans une bande (ex. ratio PD / observé)."""
    low_r, high_r = thresholds["red"]
    low_a, high_a = thresholds["amber"]
    if value < low_r or value > high_r:
        return RED
    return AMBER if value < low_a or value > high_a else GREEN


def worst(statuses: list[str]) -> str:
    """Statut le plus sévère."""
    return max(statuses, key=_RANK.__getitem__) if statuses else GREEN


def load_thresholds(path: Path) -> dict[str, Any]:
    """Seuils ``configs/monitoring.yaml``."""
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")))


def drift_report(
    service: Any, reference: pl.DataFrame, current: pl.DataFrame, thresholds: dict[str, Any]
) -> dict[str, Any]:
    """Dérive du lot ``current`` par rapport à la population de développement.

    Args:
        service: ``ScoringService`` (modèle et règles de décision).
        reference: population de référence (bloc train).
        current: lot à surveiller (sans cible).
        thresholds: seuils de monitoring.
    """
    t = thresholds["drift"]
    model = service.model
    ref = apply_category_merges(reference, model.category_merges)
    cur = apply_category_merges(current, model.category_merges)
    ref_score, cur_score = model.score(reference), model.score(current)
    ref_pd, cur_pd = model.predict_pd(reference), model.predict_pd(current)
    cutoff = service.metadata["cutoff_pd"]

    variables = []
    for f in model.features:
        v_psi = psi(
            bin_index(model.binnings[f], to_array(ref[f])),
            bin_index(model.binnings[f], to_array(cur[f])),
        )
        miss = abs(float(cur[f].is_null().mean()) - float(ref[f].is_null().mean()))
        variables.append(
            {
                "feature": f,
                "psi": v_psi,
                "psi_status": status_upper(v_psi, t["variable_psi"]),
                "missing_rate_change": miss,
                "missing_status": status_upper(miss, t["missing_rate_change"]),
            }
        )
    var_df = pd.DataFrame(variables).sort_values("psi", ascending=False)
    s_psi = score_psi(ref_score, cur_score)
    acceptance = float((cur_pd <= cutoff).mean())
    acc_change = abs(acceptance - thresholds["target_acceptance"])
    pd_change = abs(float(cur_pd.mean()) / float(ref_pd.mean()) - 1)
    indicators = {
        "score_psi": {"value": s_psi, "status": status_upper(s_psi, t["score_psi"])},
        "acceptance_rate": {
            "value": acceptance,
            "status": status_upper(acc_change, t["acceptance_rate_change"]),
        },
        "mean_pd_relative_change": {
            "value": pd_change,
            "status": status_upper(pd_change, t["mean_pd_relative_change"]),
        },
        "variables_psi_red": {
            "value": int((var_df["psi_status"] == RED).sum()),
            "status": worst([str(s) for s in var_df["psi_status"]]),
        },
        "variables_missing_red": {
            "value": int((var_df["missing_status"] == RED).sum()),
            "status": worst([str(s) for s in var_df["missing_status"]]),
        },
    }
    return {
        "n": current.height,
        "mean_score": float(cur_score.mean()),
        "reference_mean_score": float(ref_score.mean()),
        "indicators": indicators,
        "variables": var_df.to_dict(orient="records"),
        "status": worst([str(i["status"]) for i in indicators.values()]),
    }


def backtest_report(
    service: Any, cohort: pl.DataFrame, thresholds: dict[str, Any], alpha: float = 0.01
) -> dict[str, Any]:
    """Backtesting d'une cohorte dont les défauts à 12 mois sont observés (colonne ``TARGET``)."""
    t = thresholds["backtesting"]
    y = cohort["TARGET"].to_numpy()
    model = service.model
    score, pd_hat = model.score(cohort), model.predict_pd(cohort)
    gini = discrimination(y, pd_hat)["gini"]
    drop = thresholds["reference_gini"] - gini
    ratio = float(pd_hat.mean() / y.mean())
    grade_pd = {int(k): v for k, v in service.metadata["grade_pd"].items()}
    grades = grade_table(service.grade(score), y, pd_hat, grade_pd, alpha)
    rejected = int(grades["rejected"].sum())
    indicators = {
        "gini": {"value": gini, "drop": drop, "status": status_upper(drop, t["gini_drop"])},
        "pd_to_observed": {"value": ratio, "status": status_band(ratio, t["pd_to_observed"])},
        "grades_rejected_binomial": {
            "value": rejected,
            "status": status_upper(rejected, t["grades_rejected_binomial"]),
        },
        "grades_monotone": {
            "value": bool(grades["monotone"].all()),
            "status": GREEN if grades["monotone"].all() else AMBER,
        },
    }
    return {
        "n": cohort.height,
        "observed_rate": float(y.mean()),
        "indicators": indicators,
        "grades": grades.to_dict(orient="records"),
        "status": worst([str(i["status"]) for i in indicators.values()]),
    }


def recommendation(drift: dict[str, Any], backtest: dict[str, Any] | None) -> str:
    """Action recommandée à partir des statuts (règles de ``configs/monitoring.yaml``)."""
    if backtest is not None:
        if backtest["indicators"]["gini"]["status"] == RED:
            return "refonte : perte de discrimination"
        if backtest["indicators"]["pd_to_observed"]["status"] == RED or (
            backtest["indicators"]["grades_rejected_binomial"]["status"] == RED
        ):
            return "recalibrage : discrimination intacte, niveau de PD décalé"
    if drift["indicators"]["variables_psi_red"]["value"] >= 3:
        return "refonte : rupture de population sur plusieurs variables"
    if drift["status"] == RED:
        return "analyse approfondie et comité : dérive forte, backtesting à anticiper"
    if drift["status"] == AMBER or (backtest is not None and backtest["status"] == AMBER):
        return "surveillance renforcée : analyser les indicateurs orange"
    return "aucune action : modèle stable"
