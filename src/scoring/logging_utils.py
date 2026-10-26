"""Configuration centralisée de la journalisation (console et fichier)."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_HANDLER_TAG = "_scoring_handler"


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    """Configure le logger racine ; l'appel est idempotent.

    Args:
        level: niveau minimal (``DEBUG``, ``INFO``...).
        log_dir: si fourni, les logs sont aussi écrits dans ``log_dir/scoring.log``
            (rotation à 10 Mo, 5 fichiers conservés) pour garder une piste d'audit.
    """
    root = logging.getLogger()
    root.setLevel(level.upper())
    for handler in [h for h in root.handlers if getattr(h, _HANDLER_TAG, False)]:
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                log_dir / "scoring.log", maxBytes=10_000_000, backupCount=5, encoding="utf-8"
            )
        )
    for handler in handlers:
        handler.setFormatter(formatter)
        setattr(handler, _HANDLER_TAG, True)
        root.addHandler(handler)
