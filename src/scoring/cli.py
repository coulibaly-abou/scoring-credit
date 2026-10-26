"""Interface en ligne de commande : ``scoring data <commande>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from scoring.config import Config, load_config
from scoring.data.convert import convert_all
from scoring.data.download import build_manifest, download_kaggle, verify_sizes
from scoring.data.quality import run_quality_checks
from scoring.data.schema import read_schema, snapshot_schema, validate_table, write_schema
from scoring.eda import categorical_profile, target_summary, univariate_numeric
from scoring.features.build import build_features, frame_fingerprint
from scoring.logging_utils import setup_logging
from scoring.reproducibility import set_global_seed
from scoring.validation import (
    adversarial_oof,
    assign_splits,
    effective_sample_size,
    importance_weights,
    summarize_splits,
    to_numeric_matrix,
)

logger = logging.getLogger("scoring.cli")


def _cmd_download(cfg: Config, args: argparse.Namespace) -> int:
    download_kaggle(cfg.kaggle.source, cfg.kaggle.ref, cfg.paths.raw, force=args.force)
    verify_sizes(
        cfg.paths.raw, {t.file: t.bytes for t in cfg.tables.values() if t.bytes is not None}
    )
    build_manifest(cfg.paths.raw)
    return 0


def _cmd_convert(cfg: Config, args: argparse.Namespace) -> int:
    convert_all(cfg, tables=args.tables)
    return 0


def _cmd_snapshot_schemas(cfg: Config, args: argparse.Namespace) -> int:
    for name in args.tables or list(cfg.tables):
        target = cfg.paths.schemas / f"{name}.yaml"
        if target.exists() and not args.overwrite:
            logger.error("%s existe déjà ; --overwrite pour remplacer le contrat", target)
            return 1
        lf = pl.scan_parquet(cfg.paths.interim / f"{name}.parquet")
        write_schema(snapshot_schema(lf), target)
        logger.info("Contrat figé : %s", target)
    return 0


def _cmd_validate(cfg: Config, args: argparse.Namespace) -> int:
    failed = False
    for name in args.tables or list(cfg.tables):
        schema_path = cfg.paths.schemas / f"{name}.yaml"
        expected = read_schema(schema_path) if schema_path.is_file() else None
        if expected is None:
            logger.warning("%s : pas de contrat de schéma, contrôles de clé seuls", name)
        lf = pl.scan_parquet(cfg.paths.interim / f"{name}.parquet")
        report = validate_table(name, lf, cfg.tables[name], expected)
        for issue in report.issues:
            log = logger.error if issue.severity == "error" else logger.warning
            log("%s [%s] %s", name, issue.check, issue.message)
        logger.info("%s : %s", name, "OK" if report.ok else "ÉCHEC")
        failed |= not report.ok
    return 1 if failed else 0


def _cmd_quality(cfg: Config, args: argparse.Namespace) -> int:
    tables = {t: pl.scan_parquet(cfg.paths.interim / f"{t}.parquet") for t in cfg.tables}
    report = run_quality_checks(tables)
    target = cfg.paths.reports / "quality_report.json"
    _write_json(target, report)
    logger.info("Rapport qualité : %s", target)
    return 0


def _cmd_build(cfg: Config, args: argparse.Namespace) -> int:
    build_features(cfg)
    return 0


def _cmd_eda(cfg: Config, args: argparse.Namespace) -> int:
    df = pl.read_parquet(cfg.paths.processed / "features_train.parquet")
    out = cfg.paths.reports / "eda"
    _write_json(out / "target_summary.json", target_summary(df))
    univariate_numeric(df).write_csv(out / "univariate_numeric.csv")
    categorical_profile(df).write_csv(out / "categorical_profile.csv")
    logger.info("EDA écrite dans %s", out)
    return 0


def _write_json(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cmd_split(cfg: Config, args: argparse.Namespace) -> int:
    df = pl.read_parquet(cfg.paths.processed / "features_train.parquet")
    v = cfg.validation
    splits = assign_splits(df, v.strata, v.holdout_folds, v.cv_folds, cfg.project.seed)
    splits.write_parquet(cfg.paths.processed / "splits.parquet", compression="zstd")
    summary = {"fingerprint": frame_fingerprint(splits), **summarize_splits(df, splits)}
    _write_json(cfg.paths.reports / "splits_summary.json", summary)
    logger.info(
        "Découpage écrit ; groupes à cheval sur deux blocs : %d", summary["groups_spanning_splits"]
    )
    return 0 if summary["groups_spanning_splits"] == 0 else 1


def _cmd_shift(cfg: Config, args: argparse.Namespace) -> int:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    train = pl.read_parquet(cfg.paths.processed / "features_train.parquet").drop("TARGET")
    new = pl.read_parquet(cfg.paths.processed / "features_test.parquet")
    both = pl.concat([train, new])
    is_new = np.r_[np.zeros(train.height), np.ones(new.height)]
    report: dict[str, object] = {}
    variants = {
        "all_features": [c for c in new.columns if c != "SK_ID_CURR"],
        "without_bureau_balance": [
            c for c in new.columns if c != "SK_ID_CURR" and not c.startswith("BUR_BB_")
        ],
    }
    for name, columns in variants.items():
        X = to_numeric_matrix(both, columns)
        p = adversarial_oof(
            HistGradientBoostingClassifier(max_iter=100, random_state=cfg.project.seed),
            X[: train.height],
            X[train.height :],
            n_splits=3,
            seed=cfg.project.seed,
        )
        w = importance_weights(p[: train.height])
        ess = effective_sample_size(w)
        report[name] = {
            "adversarial_auc": float(roc_auc_score(is_new, p)),
            "ess": ess,
            "ess_share": ess / train.height,
        }
        logger.info("%s : %s", name, report[name])
    _write_json(cfg.paths.reports / "population_shift.json", report)
    return 0


def _cmd_select(cfg: Config, args: argparse.Namespace) -> int:
    import mlflow

    from scoring.features.select import run_selection
    from scoring.tracking import start_run

    variant = "selection_no_ext" if args.without_ext_source else "selection"
    extra = (
        {f"EXT_SOURCE_{i}": "external_score_variant_R5" for i in (1, 2, 3)}
        if args.without_ext_source
        else None
    )
    with start_run(cfg, f"feature-{variant}", tags={"phase": "4", "variant": variant}):
        summary = run_selection(cfg, n_jobs=args.n_jobs, variant=variant, extra_exclude=extra)
        mlflow.log_metrics(
            {
                "cv_auc": summary["cv_auc"] or 0.0,
                "n_selected": summary["n_selected"],
                "max_vif": summary["max_vif"] or 0.0,
            }
        )
        mlflow.log_artifacts(str(cfg.paths.reports / variant), artifact_path=variant)
    logger.info("%d variables retenues, AUC CV %.4f", summary["n_selected"], summary["cv_auc"] or 0)
    return 0


def _log_metrics(prefix: str, metrics: dict[str, float]) -> None:
    import mlflow

    mlflow.log_metrics({f"{prefix}_{k}": v for k, v in metrics.items()})


def _cmd_scorecard(cfg: Config, args: argparse.Namespace) -> int:
    import mlflow

    from scoring.models.train_scorecard import run_scorecard
    from scoring.tracking import start_run

    with start_run(cfg, f"scorecard-{args.selection}", tags={"phase": "5", "model": "scorecard"}):
        report = run_scorecard(cfg, selection=args.selection)
        for block, metrics in report["metrics"].items():
            _log_metrics(block, metrics)
        out = "scorecard" if args.selection == "selection" else f"scorecard_{args.selection}"
        mlflow.log_artifacts(str(cfg.paths.reports / out), artifact_path=out)
    return 1 if report["wrong_sign"] else 0


def _cmd_challenger(cfg: Config, args: argparse.Namespace) -> int:
    import mlflow

    from scoring.models.train_challenger import run_challenger
    from scoring.tracking import start_run

    with start_run(cfg, "challenger-lightgbm", tags={"phase": "6", "model": "lightgbm"}):
        report = run_challenger(cfg, n_trials=args.n_trials)
        mlflow.log_params({f"lgb_{k}": v for k, v in report["best_params"].items()})
        for name, metrics in report["metrics_validation"].items():
            _log_metrics(f"validation_{name}", metrics)
        mlflow.log_artifacts(str(cfg.paths.reports / "challenger"), artifact_path="challenger")
    return 0


def _cmd_evaluate(cfg: Config, args: argparse.Namespace) -> int:
    import mlflow

    from scoring.models.evaluate import run_evaluation
    from scoring.tracking import start_run

    with start_run(cfg, "evaluation-test", tags={"phase": "7", "test_evaluation": "true"}):
        report = run_evaluation(cfg)
        for name, metrics in report["discrimination_calibration"].items():
            _log_metrics(f"test_{name}", {k: v for k, v in metrics.items() if isinstance(v, float)})
        mlflow.log_artifacts(str(cfg.paths.reports / "evaluation"), artifact_path="evaluation")
    return 0


def _cmd_decide(cfg: Config, args: argparse.Namespace) -> int:
    import mlflow

    from scoring.models.decide import run_decision
    from scoring.tracking import start_run

    with start_run(cfg, "decision-strategy", tags={"phase": "8"}):
        run_decision(cfg)
        mlflow.log_artifacts(str(cfg.paths.reports / "decision"), artifact_path="decision")
    return 0


def _cmd_audit(cfg: Config, args: argparse.Namespace) -> int:
    import mlflow

    from scoring.models.audit import run_audit
    from scoring.tracking import start_run

    with start_run(cfg, "explainability-fairness", tags={"phase": "9"}):
        run_audit(cfg)
        mlflow.log_artifacts(str(cfg.paths.reports / "audit"), artifact_path="audit")
    return 0


def _cmd_bundle(cfg: Config, args: argparse.Namespace) -> int:
    from scoring.serving.bundle import build_bundle, register_bundle
    from scoring.tracking import start_run

    bundle = build_bundle(cfg)
    logger.info("Bundle écrit : %s", bundle)
    if args.register:
        with start_run(cfg, "deployment-bundle", tags={"phase": "10"}):
            uri = register_bundle(cfg, bundle)
        logger.info("Modèle enregistré : %s", uri)
    return 0


def _cmd_monitor(cfg: Config, args: argparse.Namespace) -> int:
    from scoring.models.train_scorecard import load_block
    from scoring.monitoring import backtest_report, drift_report, load_thresholds, recommendation
    from scoring.serving.service import ScoringService

    service = ScoringService.load(cfg.root / "artifacts" / "bundle")
    thresholds = load_thresholds(cfg.root / "configs" / "monitoring.yaml")
    reference = load_block(cfg, "train")
    batches = {
        "mois_A_bloc_test": load_block(cfg, "test"),
        "mois_B_application_test": pl.read_parquet(cfg.paths.processed / "features_test.parquet"),
    }
    report = {}
    for name, batch in batches.items():
        drift = drift_report(service, reference, batch, thresholds)
        backtest = (
            backtest_report(service, batch, thresholds) if "TARGET" in batch.columns else None
        )
        report[name] = {
            "drift": drift,
            "backtest": backtest,
            "recommendation": recommendation(drift, backtest),
        }
        logger.info("%s : dérive %s, %s", name, drift["status"], report[name]["recommendation"])
    _write_json(cfg.paths.reports / "monitoring" / "monitoring_report.json", report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construit le parseur d'arguments."""
    parser = argparse.ArgumentParser(prog="scoring", description=__doc__)
    groups = parser.add_subparsers(dest="group", required=True)
    data = groups.add_parser("data", help="acquisition et contrôle des données")
    commands = data.add_subparsers(dest="command", required=True)

    download = commands.add_parser(
        "download", help="télécharger depuis Kaggle et écrire le manifeste"
    )
    download.add_argument("--force", action="store_true", help="retélécharger l'archive")
    download.set_defaults(func=_cmd_download)

    for name, func, help_ in (
        ("convert", _cmd_convert, "convertir les CSV bruts en Parquet"),
        ("snapshot-schemas", _cmd_snapshot_schemas, "figer les contrats de schéma"),
        ("validate", _cmd_validate, "valider les Parquet contre leur contrat"),
    ):
        sub = commands.add_parser(name, help=help_)
        sub.add_argument("--tables", nargs="+", help="sous-ensemble de tables")
        sub.set_defaults(func=func)
        if name == "snapshot-schemas":
            sub.add_argument("--overwrite", action="store_true")
    commands.add_parser("quality", help="rapport qualité des tables brutes").set_defaults(
        func=_cmd_quality
    )
    commands.add_parser("build", help="construire la table de modélisation").set_defaults(
        func=_cmd_build
    )
    eda = groups.add_parser("eda", help="analyses exploratoires sur features_train")
    eda.set_defaults(func=_cmd_eda)
    groups.add_parser("split", help="découpage train/validation/test et plis de CV").set_defaults(
        func=_cmd_split
    )
    groups.add_parser(
        "shift", help="validation adversariale train vs application_test"
    ).set_defaults(func=_cmd_shift)
    select = groups.add_parser("select", help="binning, WOE/IV et sélection des variables")
    select.add_argument("--n-jobs", type=int, default=-1, help="processus parallèles")
    select.add_argument(
        "--without-ext-source",
        action="store_true",
        help="variante sans les scores externes EXT_SOURCE_* (risque R5)",
    )
    select.set_defaults(func=_cmd_select)
    scorecard = groups.add_parser("scorecard", help="scorecard logistique champion (Phase 5)")
    scorecard.add_argument(
        "--selection",
        default="selection",
        choices=["selection", "selection_no_ext"],
        help="variante de sélection de la Phase 4",
    )
    scorecard.set_defaults(func=_cmd_scorecard)
    challenger = groups.add_parser("challenger", help="challenger LightGBM (Phase 6)")
    challenger.add_argument("--n-trials", type=int, default=None, help="essais Optuna")
    challenger.set_defaults(func=_cmd_challenger)
    groups.add_parser("evaluate", help="évaluation finale sur le bloc test (Phase 7)").set_defaults(
        func=_cmd_evaluate
    )
    groups.add_parser("decide", help="cut-off, swap-set, reject inference (Phase 8)").set_defaults(
        func=_cmd_decide
    )
    groups.add_parser("audit", help="motifs de refus, SHAP et équité (Phase 9)").set_defaults(
        func=_cmd_audit
    )
    bundle = groups.add_parser("bundle", help="bundle de déploiement (Phase 10)")
    bundle.add_argument(
        "--register", action="store_true", help="enregistrer dans le Model Registry"
    )
    bundle.set_defaults(func=_cmd_bundle)
    groups.add_parser("monitor", help="dérive et backtesting simulés (Phase 11)").set_defaults(
        func=_cmd_monitor
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée de la commande ``scoring``."""
    args = build_parser().parse_args(argv)
    cfg = load_config()
    setup_logging(cfg.logging.level, cfg.paths.logs)
    set_global_seed(cfg.project.seed)
    unknown = set(getattr(args, "tables", None) or []) - cfg.tables.keys()
    if unknown:
        logger.error("Tables inconnues : %s", sorted(unknown))
        return 2
    code: int = args.func(cfg, args)
    return code


if __name__ == "__main__":
    sys.exit(main())
