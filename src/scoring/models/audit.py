"""Orchestration de la Phase 9 : motifs de refus, SHAP, audit d'équité, arbitrages."""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl

from scoring.config import Config
from scoring.explain import (
    global_importance,
    load_reason_codes,
    reason_stability,
    scorecard_reasons,
    shap_values,
)
from scoring.fairness import group_metrics, proxy_strength
from scoring.models.metrics import discrimination
from scoring.models.scorecard import ScorecardModel
from scoring.models.train_scorecard import load_block

logger = logging.getLogger(__name__)

SHAP_SAMPLE = 10000


def protected_groups(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Attributs protégés audités (jamais utilisés par le modèle)."""
    age = df["APP_AGE_YEARS"].to_numpy()
    return {
        "sexe": df["CODE_GENDER"].fill_null("?").to_numpy(),
        "age": np.where(
            age < 30, "1. < 30 ans", np.where(age < 50, "2. 30-49 ans", "3. >= 50 ans")
        ),
    }


def _main_threshold(cfg: Config, model: str) -> float:
    report = json.loads((cfg.paths.reports / "decision" / "report.json").read_text("utf-8"))
    return float(report["scenarios"][f"{model} | principal (>= 80 %)"]["validation"]["cutoff_pd"])


def _refit_without(
    cfg: Config, base: ScorecardModel, drop: str, train: pl.DataFrame, valid: pl.DataFrame
) -> ScorecardModel:
    features = [f for f in base.features if f != drop]
    model = ScorecardModel(
        features, {f: base.binnings[f] for f in features}, base.category_merges, base.scaling
    ).fit(train, train["TARGET"].to_numpy())
    return model.calibrate(valid, valid["TARGET"].to_numpy(), base.calibration_method or "platt")


def run_audit(cfg: Config) -> dict[str, Any]:
    """Audit d'explicabilité et d'équité ; écrit ``reports/audit``."""
    train, valid, test = (load_block(cfg, s) for s in ("train", "validation", "test"))
    y_te = test["TARGET"].to_numpy()
    artifacts = cfg.root / "artifacts"
    champion = joblib.load(artifacts / "scorecard.joblib")
    catalogue = load_reason_codes(cfg.root / "configs" / "reason_codes.yaml")
    missing = set(champion.features) - set(catalogue)
    if missing:  # échec immédiat : un refus non explicable ne doit jamais être produit
        raise ValueError(f"Motifs manquants dans le catalogue : {sorted(missing)}")
    challenger = joblib.load(artifacts / "challenger.joblib")

    out = cfg.paths.reports / "audit"
    out.mkdir(parents=True, exist_ok=True)
    groups = protected_groups(test)
    pd_models = {"champion": champion.predict_pd(test), "challenger": challenger.predict_pd(test)}
    thresholds = {m: _main_threshold(cfg, m) for m in pd_models}

    fairness_tables = []
    for model, p in pd_models.items():
        accepted = p <= thresholds[model]
        for attribute, g in groups.items():
            fairness_tables.append(
                group_metrics(g, accepted, y_te, p).assign(model=model, attribute=attribute)
            )
    fairness = pd.concat(fairness_tables, ignore_index=True)
    fairness.to_csv(out / "fairness.csv", index=False)

    # Proxys : les variables du champion permettent-elles de reconstituer l'attribut ?
    W = champion.woe_matrix(test)
    is_male = (test["CODE_GENDER"] == "M").fill_null(False).to_numpy().astype(int)
    is_young = (test["APP_AGE_YEARS"] < 30).to_numpy().astype(int)
    proxies = pd.concat(
        [
            proxy_strength(W, champion.features, is_male, cfg.project.seed).assign(
                attribute="sexe (homme)"
            ),
            proxy_strength(W, champion.features, is_young, cfg.project.seed).assign(
                attribute="âge < 30 ans"
            ),
        ]
    )
    proxies.to_csv(out / "proxies.csv", index=False)

    # Arbitrage performance / équité : champion sans le proxy le plus fort du sexe.
    occupation_free = _refit_without(cfg, champion, "OCCUPATION_TYPE", train, valid)
    p_free_va = occupation_free.predict_pd(valid)
    free_threshold = float(np.quantile(p_free_va, cfg.economics.acceptance.main))
    p_free = occupation_free.predict_pd(test)
    trade_off = []
    for name, p, thr in [
        ("champion", pd_models["champion"], thresholds["champion"]),
        ("champion sans OCCUPATION_TYPE", p_free, free_threshold),
    ]:
        accepted = p <= thr
        sex = group_metrics(groups["sexe"], accepted, y_te, p)
        age = group_metrics(groups["age"], accepted, y_te, p)
        trade_off.append(
            {
                "model": name,
                "gini_test": discrimination(y_te, p)["gini"],
                "acceptance_rate": float(accepted.mean()),
                "bad_rate_accepted": float(y_te[accepted].mean()),
                "disparate_impact_sex": float(sex["disparate_impact"].min()),
                "disparate_impact_age": float(age["disparate_impact"].min()),
                "equal_opportunity_gap_sex": float(sex["equal_opportunity_gap"].min()),
            }
        )
    pd.DataFrame(trade_off).to_csv(out / "trade_off.csv", index=False)

    # Motifs de refus du champion (refusés du bloc test).
    refused = pd_models["champion"] > thresholds["champion"]
    refused_df = test.filter(pl.Series(refused))
    reasons = scorecard_reasons(champion, refused_df, catalogue)
    first = Counter(r[0]["code"] + " " + r[0]["label"] for r in reasons if r)
    any_top3 = Counter(x["code"] + " " + x["label"] for r in reasons for x in r)
    pd.DataFrame(
        [
            {"reason": k, "share_first": first[k] / len(reasons), "share_top3": v / len(reasons)}
            for k, v in any_top3.most_common()
        ]
    ).to_csv(out / "reason_codes_refused.csv", index=False)
    examples = [
        {
            "SK_ID_CURR": int(refused_df["SK_ID_CURR"][i]),
            "score": float(champion.score(refused_df[i])[0]),
            "pd": float(champion.predict_pd(refused_df[i])[0]),
            "reasons": reasons[i],
        }
        for i in range(min(3, len(reasons)))
    ]

    # SHAP du challenger (échantillon du test) et concordance du 1er motif avec le champion.
    sample = test.sample(min(SHAP_SAMPLE, test.height), seed=cfg.project.seed)
    sv = shap_values(challenger, sample)
    importance = global_importance(sv, challenger.features)
    importance.to_csv(out / "shap_importance_challenger.csv", index=False)
    both_refused = (champion.predict_pd(sample) > thresholds["champion"]) & (
        challenger.predict_pd(sample) > thresholds["challenger"]
    )
    champion_reasons = scorecard_reasons(
        champion, sample.filter(pl.Series(both_refused)), catalogue
    )
    sv_refused = sv[both_refused]
    challenger_first = [
        [{"feature": challenger.features[int(np.argmax(row))]}] for row in sv_refused
    ]
    agreement = (
        reason_stability(champion_reasons, challenger_first)
        if len(champion_reasons)
        else float("nan")
    )

    report = {
        "thresholds_pd": thresholds,
        "fairness_summary": {
            f"{r.model} | {r.attribute}": {
                "min_disparate_impact": float(
                    fairness[(fairness.model == r.model) & (fairness.attribute == r.attribute)][
                        "disparate_impact"
                    ].min()
                ),
            }
            for r in fairness[["model", "attribute"]].drop_duplicates().itertuples()
        },
        "proxy_auc_all_features": {
            row.attribute: float(row.proxy_auc)
            for row in proxies[proxies.feature == "ENSEMBLE DES VARIABLES"].itertuples()
        },
        "trade_off": trade_off,
        "n_refused_test": int(refused.sum()),
        "reason_examples": examples,
        "shap_top10": importance.head(10).to_dict(orient="records"),
        "first_reason_agreement_champion_challenger": agreement,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, default=str, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Audit écrit dans %s", out)
    return report
