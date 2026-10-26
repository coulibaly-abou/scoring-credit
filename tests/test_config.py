from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from scoring.config import ROOT_ENV_VAR, find_project_root, load_config


def test_paths_are_absolute_under_root(cfg, project_root: Path) -> None:
    assert cfg.paths.raw == project_root / "data" / "raw"
    assert all(p.is_absolute() for p in cfg.paths.model_dump().values())


def test_validated_decisions_are_encoded(cfg) -> None:
    # D5 et D9 (docs/00_cadrage.md) : un changement de ces valeurs doit être volontaire.
    assert cfg.economics.lgd == pytest.approx(0.60)
    assert cfg.economics.net_margin == pytest.approx(0.05)
    assert cfg.economics.acceptance.main == pytest.approx(0.80)
    assert sorted(cfg.economics.acceptance.sensitivity) == pytest.approx([0.70, 0.90])


def test_break_even_pd(cfg) -> None:
    assert cfg.economics.break_even_pd == pytest.approx(0.05 / 0.65)


def test_application_train_contract(cfg) -> None:
    table = cfg.tables["application_train"]
    assert table.key == ["SK_ID_CURR"]
    assert table.target == "TARGET"


def _rewrite_economics(root: Path, **overrides: object) -> None:
    path = root / "configs" / "economics.yaml"
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    content.update(overrides)
    path.write_text(yaml.safe_dump(content), encoding="utf-8")


@pytest.mark.parametrize("overrides", [{"lgd": 1.5}, {"net_margin": 0.0}, {"unknown_key": 1}])
def test_invalid_economics_rejected(project_root: Path, overrides: dict[str, object]) -> None:
    _rewrite_economics(project_root, **overrides)
    with pytest.raises(ValidationError):
        load_config(project_root)


def test_invalid_acceptance_rejected(project_root: Path) -> None:
    _rewrite_economics(project_root, acceptance={"main": 0.8, "sensitivity": [0.7, 1.2]})
    with pytest.raises(ValidationError):
        load_config(project_root)


def test_root_from_env(monkeypatch: pytest.MonkeyPatch, project_root: Path) -> None:
    monkeypatch.setenv(ROOT_ENV_VAR, str(project_root))
    assert find_project_root() == project_root.resolve()


def test_root_from_parent_dirs(monkeypatch: pytest.MonkeyPatch, project_root: Path) -> None:
    monkeypatch.delenv(ROOT_ENV_VAR, raising=False)
    nested = project_root / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    assert find_project_root() == project_root.resolve()
