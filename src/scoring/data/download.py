"""Téléchargement des données Kaggle et manifeste d'intégrité.

Le manifeste (nom, taille, SHA-256 de chaque fichier brut) fige la version exacte
des données utilisées. Son empreinte est attachée à chaque run MLflow : c'est
l'équivalent léger d'un versioning DVC, suffisant tant qu'il n'y a pas de
stockage distant partagé.
"""

from __future__ import annotations

import hashlib
import json
import logging
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import requests

logger = logging.getLogger(__name__)

MANIFEST_NAME = "MANIFEST.json"

_CHUNK = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """Calcule le SHA-256 d'un fichier par blocs (fichiers de plusieurs Go)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, dest: Path) -> list[Path]:
    """Extrait une archive zip en refusant tout chemin qui sortirait de ``dest``.

    Une archive téléchargée est une donnée non fiable : un membre nommé
    ``../../x`` (zip slip) pourrait écraser un fichier hors du répertoire cible.

    Raises:
        ValueError: si un membre de l'archive sort de ``dest``.
    """
    dest = dest.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"Membre d'archive hors destination refusé : {member.filename}")
        zf.extractall(dest)
        extracted = [(dest / m.filename).resolve() for m in zf.infolist() if not m.is_dir()]
    return extracted


def download_kaggle(
    source: Literal["competition", "dataset"], ref: str, raw_dir: Path, force: bool = False
) -> list[Path]:
    """Télécharge et décompresse une compétition ou un dataset Kaggle.

    Une compétition exige d'avoir accepté ses règles sur kaggle.com (sinon 403) ;
    un dataset public est téléchargeable directement.

    Args:
        source: ``competition`` ou ``dataset``.
        ref: identifiant (``home-credit-default-risk`` ou ``owner/slug``).
        raw_dir: répertoire de destination.
        force: retélécharger même si l'archive est déjà présente.

    Returns:
        Les fichiers extraits.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi  # import différé : paquet lourd

    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / f"{ref.split('/')[-1]}.zip"
    if force or not archive.is_file():
        api = KaggleApi()
        try:
            api.authenticate()
        except SystemExit as exc:  # kaggle>=2 appelle sys.exit(1) sans identifiants
            raise RuntimeError(
                "Identifiants Kaggle introuvables : voir README, section « Données »."
            ) from exc
        logger.info("Téléchargement du %s %s vers %s", source, ref, raw_dir)
        try:
            if source == "competition":
                api.competition_download_files(ref, path=str(raw_dir), force=force, quiet=False)
            else:
                api.dataset_download_files(ref, path=str(raw_dir), force=force, quiet=False)
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 403:
                raise PermissionError(
                    f"Kaggle refuse l'accès (403) à {ref} : pour une compétition, accepter "
                    "ses règles sur kaggle.com puis relancer."
                ) from exc
            raise
    else:
        logger.info("Archive déjà présente, téléchargement ignoré : %s", archive)

    files = safe_extract(archive, raw_dir)
    logger.info("%d fichiers extraits", len(files))
    return files


def verify_sizes(raw_dir: Path, expected: Mapping[str, int]) -> None:
    """Vérifie que chaque fichier brut a exactement la taille officielle attendue.

    Garde-fou quand la source est une copie tierce : une taille différente
    révèle un fichier tronqué, ré-encodé ou modifié.

    Raises:
        ValueError: si un fichier manque ou diffère de la taille attendue.
    """
    errors = []
    for name, size in expected.items():
        path = raw_dir / name
        if not path.is_file():
            errors.append(f"{name} : absent")
        elif (actual := path.stat().st_size) != size:
            errors.append(f"{name} : {actual} octets, {size} attendus")
    if errors:
        raise ValueError("Fichiers non conformes à la source officielle : " + "; ".join(errors))
    logger.info("Tailles conformes à la source officielle (%d fichiers)", len(expected))


def build_manifest(raw_dir: Path, pattern: str = "*.csv") -> Path:
    """Écrit ``MANIFEST.json`` (taille et SHA-256 de chaque fichier brut).

    Returns:
        Le chemin du manifeste.
    """
    entries = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in sorted(raw_dir.glob(pattern))
    }
    if not entries:
        raise FileNotFoundError(f"Aucun fichier {pattern} dans {raw_dir}")
    manifest = raw_dir / MANIFEST_NAME
    manifest.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info("Manifeste écrit : %s (%d fichiers)", manifest, len(entries))
    return manifest
