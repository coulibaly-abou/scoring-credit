"""Assemblage de la table de modélisation : une ligne par demande (``SK_ID_CURR``).

Les agrégats des tables secondaires sont calculés une seule fois sur tous les
clients (train et test), puis joints à gauche sur chaque demande. Une demande sans
historique dans une table garde 0 pour les comptages et un manquant pour les
ratios : « aucun crédit » n'est pas la même information que « ratio inconnu ».
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import polars as pl

from scoring.config import Config
from scoring.data.cleaning import clean_application, clean_secondary
from scoring.features.aggregations import (
    APPLICATION_FEATURES,
    KEY,
    FeatureBlock,
    application_features,
    bureau_features,
    credit_card_features,
    installments_features,
    pos_cash_features,
    previous_features,
)

logger = logging.getLogger(__name__)

SPLITS = {"train": "application_train", "test": "application_test"}
ROW_GROUP_SIZE = 100_000
"""Fixé : sinon le découpage du Parquet dépend du parallélisme et le fichier change
d'une exécution à l'autre alors que son contenu est identique."""


def frame_fingerprint(df: pl.DataFrame) -> str:
    """Empreinte SHA-256 du contenu (schéma + valeurs), indépendante de l'encodage du fichier.

    Repose sur ``hash_rows`` (graine fixe), stable pour une version donnée de polars :
    la version est donc enregistrée avec l'empreinte.
    """
    digest = hashlib.sha256(str(df.schema).encode())
    digest.update(df.hash_rows(seed=0).to_numpy().tobytes())
    return digest.hexdigest()


def _scan(cfg: Config, table: str) -> pl.LazyFrame:
    return pl.scan_parquet(cfg.paths.interim / f"{table}.parquet")


def build_blocks(tables: dict[str, pl.LazyFrame]) -> list[FeatureBlock]:
    """Nettoie les tables secondaires et calcule les blocs d'agrégats."""
    clean = {name: clean_secondary(lf, name) for name, lf in tables.items()}
    return [
        bureau_features(clean["bureau"], clean["bureau_balance"]),
        previous_features(clean["previous_application"]),
        installments_features(clean["installments_payments"]),
        pos_cash_features(clean["pos_cash_balance"]),
        credit_card_features(clean["credit_card_balance"]),
    ]


def assemble(application: pl.LazyFrame, blocks: list[FeatureBlock]) -> pl.LazyFrame:
    """Joint la demande nettoyée et enrichie aux blocs d'agrégats."""
    lf = application_features(clean_application(application))
    for block in blocks:
        lf = lf.join(block.frame, on=KEY, how="left")
    zero_filled = [f.name for b in blocks for f in b.features if f.fill_zero]
    # Tri explicite : l'ordre de sortie d'une jointure polars n'est pas garanti, et un
    # ordre instable rendrait le découpage train/test (Phase 3) non reproductible.
    return lf.with_columns(pl.col(zero_filled).fill_null(0)).sort(KEY)


def feature_dictionary(blocks: list[FeatureBlock]) -> pl.DataFrame:
    """Dictionnaire des variables construites (nom, source, définition)."""
    rows = [("application", name, desc) for name, _, desc in APPLICATION_FEATURES]
    rows += [(b.source, f.name, f.description) for b in blocks for f in b.features]
    rows.append(("application", "DAYS_EMPLOYED_ANOM", "Indicateur DAYS_EMPLOYED = 365243"))
    return pl.DataFrame(rows, schema=["source", "feature", "description"], orient="row")


def build_features(cfg: Config) -> dict[str, Path]:
    """Construit ``data/processed/features_{train,test}.parquet``, leur manifeste et le dictionnaire.

    Returns:
        Les chemins écrits, par nom logique.
    """
    secondary = [
        "bureau",
        "bureau_balance",
        "previous_application",
        "installments_payments",
        "pos_cash_balance",
        "credit_card_balance",
    ]
    blocks = build_blocks({t: _scan(cfg, t) for t in secondary})
    # Matérialisés une fois : réutilisés par train et test sans recalcul.
    materialised = [FeatureBlock(b.source, b.frame.collect().lazy(), b.features) for b in blocks]
    out = cfg.paths.processed
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    manifest: dict[str, object] = {"polars_version": pl.__version__}
    for split, table in SPLITS.items():
        path = out / f"features_{split}.parquet"
        df = assemble(_scan(cfg, table), materialised).collect().rechunk()
        df.write_parquet(path, compression="zstd", row_group_size=ROW_GROUP_SIZE)
        manifest[split] = {"rows": df.height, "columns": df.width, "sha256": frame_fingerprint(df)}
        logger.info("%s : %d lignes x %d colonnes -> %s", split, df.height, df.width, path)
        written[split] = path
    manifest_path = out / "features_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    written["manifest"] = manifest_path
    # Dictionnaire versionné (reports/) : il alimente le dossier de modélisation.
    cfg.paths.reports.mkdir(parents=True, exist_ok=True)
    dictionary = cfg.paths.reports / "feature_dictionary.csv"
    feature_dictionary(blocks).write_csv(dictionary)
    written["dictionary"] = dictionary
    return written
