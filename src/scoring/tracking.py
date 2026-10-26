"""Tracking MLflow avec métadonnées d'audit.

Chaque run enregistre de quoi le reproduire : commit git (et état « dirty »),
empreinte du manifeste des données brutes, graine et configuration complète.
Un validateur doit pouvoir relier n'importe quelle métrique à un état exact
du code et des données.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow

from scoring.config import Config
from scoring.data.download import MANIFEST_NAME


def flatten_params(params: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Aplatit un dictionnaire imbriqué en clés pointées (``economics.lgd``)."""
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten_params(value, prefix=f"{name}."))
        else:
            flat[name] = str(value)
    return flat


def get_git_info(root: Path) -> dict[str, str]:
    """Retourne le commit courant et l'état du dépôt (``unknown`` hors dépôt git)."""

    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain"))
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    return {"git_commit": commit, "git_dirty": str(dirty).lower()}


def manifest_digest(raw_dir: Path) -> str:
    """Empreinte SHA-256 du manifeste des données brutes, ou ``missing``."""
    manifest = raw_dir / MANIFEST_NAME
    if not manifest.is_file():
        return "missing"
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def resolve_tracking_uri(uri: str, root: Path) -> str:
    """Rend absolue une URI SQLite relative, pour qu'elle ne dépende pas du répertoire courant."""
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        db_path = Path(uri.removeprefix(prefix))
        if not db_path.is_absolute():
            return f"{prefix}{(root / db_path).resolve().as_posix()}"
    return uri


@contextmanager
def start_run(cfg: Config, run_name: str, tags: Mapping[str, str] | None = None) -> Iterator[Any]:
    """Ouvre un run MLflow avec les métadonnées d'audit du projet.

    Args:
        cfg: configuration chargée.
        run_name: nom lisible du run (ex. ``scorecard-v1``).
        tags: tags additionnels.

    Yields:
        Le run MLflow actif.
    """
    mlflow.set_tracking_uri(resolve_tracking_uri(cfg.mlflow.tracking_uri, cfg.root))
    if mlflow.get_experiment_by_name(cfg.mlflow.experiment) is None:
        artifact_dir = (cfg.root / cfg.mlflow.artifact_location).resolve()
        mlflow.create_experiment(cfg.mlflow.experiment, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(cfg.mlflow.experiment)

    audit_tags = {
        **get_git_info(cfg.root),
        "data_manifest_sha256": manifest_digest(cfg.paths.raw),
        "python_version": platform.python_version(),
        "seed": str(cfg.project.seed),
        **(tags or {}),
    }
    with mlflow.start_run(run_name=run_name, tags=audit_tags) as run:
        mlflow.log_params(flatten_params(cfg.model_dump(mode="json", exclude={"tables"})))
        yield run
