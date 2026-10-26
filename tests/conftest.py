from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest

from scoring.config import Config, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    """Copie isolée du dépôt (configs sans les contrats figés) : on n'écrit jamais dans le vrai projet."""
    (tmp_path / "pyproject.toml").touch()
    shutil.copytree(
        REPO_ROOT / "configs", tmp_path / "configs", ignore=shutil.ignore_patterns("schemas")
    )
    return tmp_path


@pytest.fixture
def cfg(project_root: Path) -> Config:
    return load_config(project_root)


@pytest.fixture
def application_df() -> pl.DataFrame:
    """Mini table `application_train` synthétique, conforme au contrat."""
    return pl.DataFrame(
        {
            "SK_ID_CURR": [100001, 100002, 100003, 100004],
            "TARGET": [0, 1, 0, 0],
            "AMT_CREDIT": [406597.5, 1293502.5, 135000.0, 312682.5],
            "DAYS_EMPLOYED": [-637, -1188, 365243, -3039],
            "NAME_CONTRACT_TYPE": ["Cash loans", "Cash loans", "Revolving loans", "Cash loans"],
        }
    )
