"""Construction du bundle de déploiement et enregistrement dans le Model Registry MLflow.

Le bundle fige **tout** ce qui détermine une décision, avec sa provenance :
modèle (binnings + coefficients + calibration), bornes et PD des classes, cut-off
et bande d'étude manuelle, catalogue des motifs, schéma d'entrée, commit git et
performance de test. Deux bundles de même version donnent les mêmes décisions.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from scoring.config import Config
from scoring.explain import load_reason_codes
from scoring.tracking import get_git_info


def build_bundle(cfg: Config) -> Path:
    """Écrit ``artifacts/bundle/{model.joblib, metadata.json}`` et renvoie le dossier."""
    dc = cfg.deployment
    reports = cfg.paths.reports
    model = joblib.load(cfg.root / "artifacts" / "scorecard.joblib")
    decision = json.loads((reports / "decision" / "report.json").read_text("utf-8"))
    evaluation = json.loads((reports / "evaluation" / "report.json").read_text("utf-8"))
    grades = pd.read_csv(reports / "evaluation" / "grades_champion.csv")
    catalogue = load_reason_codes(cfg.root / "configs" / "reason_codes.yaml")
    git = get_git_info(cfg.root)
    created = datetime.now(UTC)
    version = f"{dc.model_name}-{created:%Y%m%d}-{git['git_commit'][:8]}"

    metadata: dict[str, Any] = {
        "model_name": dc.model_name,
        "model_version": version,
        "created_at": created.isoformat(timespec="seconds"),
        "git_commit": git["git_commit"],
        "git_dirty": git["git_dirty"],
        "features": list(model.features),
        "input_schema": {
            f: "categorical" if model.binnings[f].dtype == "categorical" else "numerical"
            for f in model.features
        },
        "cutoff_scenario": dc.cutoff_scenario,
        "cutoff_pd": decision["scenarios"][dc.cutoff_scenario]["validation"]["cutoff_pd"],
        "manual_review_relative_band": dc.manual_review_relative_band,
        "external_score_features": dc.external_score_features,
        "grade_edges": evaluation["rating_grades"]["champion"]["score_edges"],
        "grade_pd": {str(int(r.grade)): float(r.grade_pd) for r in grades.itertuples()},
        "reason_codes": {f: {"code": c.code, "label": c.label} for f, c in catalogue.items()},
        "test_gini": evaluation["discrimination_calibration"]["champion"]["gini"],
        "calibration_method": model.calibration_method,
    }
    out = cfg.root / "artifacts" / "bundle"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    joblib.dump(model, out / "model.joblib")
    (out / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def register_bundle(cfg: Config, bundle_dir: Path) -> str:
    """Enregistre le bundle comme modèle ``pyfunc`` versionné dans le Model Registry."""
    import mlflow

    from scoring.serving.mlflow_model import ScorecardPyfunc

    info = mlflow.pyfunc.log_model(
        name="scorecard",
        python_model=ScorecardPyfunc(),
        artifacts={"bundle": str(bundle_dir)},
        registered_model_name=cfg.deployment.model_name,
        code_paths=[str(cfg.root / "src" / "scoring")],
    )
    return str(info.model_uri)
