from __future__ import annotations

from pathlib import Path

import pytest

from scoring.data.download import MANIFEST_NAME
from scoring.tracking import (
    flatten_params,
    get_git_info,
    manifest_digest,
    resolve_tracking_uri,
    start_run,
)


def test_flatten_params() -> None:
    nested = {"economics": {"lgd": 0.6, "acceptance": {"main": 0.8}}, "seed": 42}
    assert flatten_params(nested) == {
        "economics.lgd": "0.6",
        "economics.acceptance.main": "0.8",
        "seed": "42",
    }


def test_git_info_outside_repo(tmp_path: Path) -> None:
    # tmp_path n'est pas forcément hors de tout dépôt : on vérifie seulement le contrat.
    info = get_git_info(tmp_path)
    assert set(info) == {"git_commit", "git_dirty"}


def test_manifest_digest(tmp_path: Path) -> None:
    assert manifest_digest(tmp_path) == "missing"
    (tmp_path / MANIFEST_NAME).write_text("{}", encoding="utf-8")
    assert len(manifest_digest(tmp_path)) == 64


def test_relative_sqlite_uri_is_anchored_to_root(tmp_path: Path) -> None:
    uri = resolve_tracking_uri("sqlite:///mlruns.db", tmp_path)
    assert uri == f"sqlite:///{(tmp_path / 'mlruns.db').resolve().as_posix()}"
    assert resolve_tracking_uri("http://mlflow:5000", tmp_path) == "http://mlflow:5000"


@pytest.mark.slow
def test_start_run_logs_audit_metadata(cfg) -> None:
    import mlflow

    with start_run(cfg, run_name="test") as run:
        mlflow.log_metric("gini", 0.5)
    logged = mlflow.get_run(run.info.run_id).data
    assert logged.params["economics.lgd"] == "0.6"
    assert logged.tags["seed"] == "42"
    assert logged.tags["data_manifest_sha256"] == "missing"
    assert {"git_commit", "git_dirty", "python_version"} <= logged.tags.keys()
