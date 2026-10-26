"""Interface en ligne de commande : ``scoring data <commande>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence

import polars as pl

from scoring.config import Config, load_config
from scoring.data.convert import convert_all
from scoring.data.download import build_manifest, download_kaggle, verify_sizes
from scoring.data.quality import run_quality_checks
from scoring.data.schema import read_schema, snapshot_schema, validate_table, write_schema
from scoring.eda import categorical_profile, target_summary, univariate_numeric
from scoring.features.build import build_features
from scoring.logging_utils import setup_logging
from scoring.reproducibility import set_global_seed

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
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Rapport qualité : %s", target)
    return 0


def _cmd_build(cfg: Config, args: argparse.Namespace) -> int:
    build_features(cfg)
    return 0


def _cmd_eda(cfg: Config, args: argparse.Namespace) -> int:
    df = pl.read_parquet(cfg.paths.processed / "features_train.parquet")
    out = cfg.paths.reports / "eda"
    out.mkdir(parents=True, exist_ok=True)
    (out / "target_summary.json").write_text(json.dumps(target_summary(df), indent=2) + "\n")
    univariate_numeric(df).write_csv(out / "univariate_numeric.csv")
    categorical_profile(df).write_csv(out / "categorical_profile.csv")
    logger.info("EDA écrite dans %s", out)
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
