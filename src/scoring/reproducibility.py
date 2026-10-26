"""Contrôle des sources d'aléa.

``PYTHONHASHSEED`` n'agit que s'il est défini *avant* le démarrage de
l'interpréteur : il est donc exporté par le Makefile et la CI, et non ici.
Les bibliothèques qui ont leur propre générateur (LightGBM, Optuna, scikit-learn)
reçoivent la graine explicitement en paramètre ; on ne compte pas sur l'état global.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Fixe les générateurs globaux de ``random`` et ``numpy``.

    Args:
        seed: graine globale (``project.seed`` dans la configuration).
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 — pour les bibliothèques tierces qui lisent l'état global
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def make_rng(seed: int) -> np.random.Generator:
    """Retourne un générateur numpy indépendant, à privilégier dans notre code."""
    return np.random.default_rng(seed)
