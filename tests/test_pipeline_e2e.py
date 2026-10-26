"""Bout en bout : Phases 3 à 11 enchaînées sur un mini-jeu synthétique aux colonnes réelles.

Vérifie que les orchestrateurs s'appellent les uns les autres sans erreur et que
chaque phase écrit ses sorties ; la justesse statistique de chaque brique est
testée dans les fichiers de tests unitaires.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import numpy as np
import polars as pl
import pytest

from scoring.cli import main
from scoring.config import ROOT_ENV_VAR
from scoring.serving.schemas import Education, IncomeType, Occupation

pytestmark = pytest.mark.slow


def _applications(n: int, seed: int, with_target: bool) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ext = rng.uniform(0.05, 0.95, (3, n))
    late = rng.beta(1, 8, n)
    goods = rng.uniform(0.7, 1.0, n)
    annuity = rng.uniform(0.03, 0.1, n)
    age = rng.uniform(21, 68, n)
    # L'âge n'a aucun effet : il ne doit pas être sélectionné (attribut protégé, sans motif).
    logit = -2.4 - 2.2 * (ext.mean(axis=0) - 0.5) + 2.5 * late - 1.5 * (goods - 0.85)
    data: dict[str, object] = {
        "SK_ID_CURR": np.arange(seed * 100000, seed * 100000 + n),
        "CODE_GENDER": rng.choice(["F", "M"], n, p=[0.65, 0.35]),
        "DAYS_BIRTH": (-age * 365.25).astype(int),
        "DAYS_ID_PUBLISH": rng.integers(-6000, -1, n),
        "DAYS_REGISTRATION": rng.integers(-15000, -1, n).astype(float),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "APP_AGE_YEARS": age,
        "AMT_INCOME_TOTAL": rng.uniform(5e4, 5e5, n),
        "AMT_CREDIT": rng.uniform(1e5, 1.5e6, n),
        "DAYS_EMPLOYED": -rng.uniform(30, 10000, n),
        "BUR_N_CREDITS": rng.integers(0, 6, n),
        "PREV_N": rng.integers(0, 5, n),
        "NAME_INCOME_TYPE": rng.choice(list(get_args(IncomeType))[1:5], n),
        "NAME_EDUCATION_TYPE": rng.choice(list(get_args(Education))[1:], n),
        "OCCUPATION_TYPE": rng.choice(list(get_args(Occupation))[:6], n),
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.4, np.nan, ext[0]),
        "EXT_SOURCE_2": ext[1],
        "EXT_SOURCE_3": ext[2],
        "INST_LATE_SHARE": late,
        "APP_GOODS_CREDIT": goods,
        "APP_ANNUITY_CREDIT": annuity,
    }
    df = pl.DataFrame(data).with_columns(pl.col(pl.Float64).fill_nan(None))
    if with_target:
        y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
        df = df.with_columns(TARGET=pl.Series(y))
    return df


@pytest.fixture
def root(monkeypatch: pytest.MonkeyPatch, project_root: Path) -> Path:
    monkeypatch.setenv(ROOT_ENV_VAR, str(project_root))
    processed = project_root / "data" / "processed"
    processed.mkdir(parents=True)
    _applications(5000, 1, True).write_parquet(processed / "features_train.parquet")
    _applications(1500, 2, False).write_parquet(processed / "features_test.parquet")
    # Libellés pour les colonnes propres au jeu synthétique (le catalogue réel ne couvre que
    # les variables du champion réel).
    codes = project_root / "configs" / "reason_codes.yaml"
    extra = "".join(
        f'  {c}: {{code: T{i:02d}, label: "Motif de test {c}"}}\n'
        for i, c in enumerate(
            [
                "DAYS_ID_PUBLISH",
                "DAYS_REGISTRATION",
                "AMT_INCOME_TOTAL",
                "AMT_CREDIT",
                "BUR_N_CREDITS",
                "PREV_N",
                "NAME_CONTRACT_TYPE",
                "APP_AGE_YEARS",
            ]
        )
    )
    codes.write_text(codes.read_text("utf-8") + extra, encoding="utf-8")
    # Budget d'optimisation réduit pour le test.
    challenger = project_root / "configs" / "challenger.yaml"
    challenger.write_text(
        challenger.read_text("utf-8")
        .replace("n_trials: 30", "n_trials: 2")
        .replace("max_rounds: 3000", "max_rounds: 200"),
        encoding="utf-8",
    )
    return project_root


def test_full_pipeline(root: Path) -> None:
    reports = root / "reports"
    assert main(["split"]) == 0
    assert main(["select", "--n-jobs", "1"]) == 0
    assert main(["select", "--n-jobs", "1", "--without-ext-source"]) == 0
    selected = json.loads((reports / "selection" / "summary.json").read_text("utf-8"))["selected"]
    assert "EXT_SOURCE_2" in selected or "EXT_SOURCE_3" in selected

    assert main(["scorecard"]) == 0
    assert main(["scorecard", "--selection", "selection_no_ext"]) == 0
    assert main(["challenger", "--n-trials", "2"]) == 0
    assert main(["evaluate"]) == 0
    evaluation = json.loads((reports / "evaluation" / "report.json").read_text("utf-8"))
    assert evaluation["discrimination_calibration"]["champion"]["gini"] > 0.1
    assert (reports / "evaluation" / "figures" / "roc.png").is_file()

    assert main(["decide"]) == 0
    decision = json.loads((reports / "decision" / "report.json").read_text("utf-8"))
    main_scenario = decision["scenarios"]["champion | principal (>= 80 %)"]
    assert main_scenario["validation"]["acceptance_rate"] >= 0.8

    assert main(["audit"]) == 0
    assert (reports / "audit" / "fairness.csv").is_file()

    assert main(["bundle"]) == 0
    metadata = json.loads((root / "artifacts" / "bundle" / "metadata.json").read_text("utf-8"))
    assert metadata["cutoff_pd"] == pytest.approx(main_scenario["validation"]["cutoff_pd"])

    assert main(["monitor"]) == 0
    monitoring = json.loads((reports / "monitoring" / "monitoring_report.json").read_text("utf-8"))
    assert set(monitoring) == {"mois_A_bloc_test", "mois_B_application_test"}


def test_audit_blocks_feature_without_reason_code(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Une variable sans motif au catalogue (ex. l'âge, attribut protégé) doit bloquer l'audit :
    # on ne déploie pas un modèle dont un refus ne serait pas explicable.
    import scoring.models.audit as audit

    monkeypatch.setattr(audit, "load_reason_codes", lambda path: {})
    assert main(["split"]) == 0
    assert main(["select", "--n-jobs", "1"]) == 0
    assert main(["scorecard"]) == 0
    with pytest.raises(ValueError, match="Motifs manquants"):
        audit.run_audit(__import__("scoring.config", fromlist=["load_config"]).load_config(root))
