from __future__ import annotations

import hashlib
import json
import sys
import types
import zipfile
from pathlib import Path

import pytest

from scoring.data.download import (
    MANIFEST_NAME,
    build_manifest,
    download_kaggle,
    safe_extract,
    sha256_file,
    verify_sizes,
)


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "f.csv"
    path.write_bytes(b"a,b\n1,2\n")
    assert sha256_file(path) == hashlib.sha256(b"a,b\n1,2\n").hexdigest()


def test_safe_extract(tmp_path: Path) -> None:
    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("bureau.csv", "SK_ID_BUREAU\n1\n")
    dest = tmp_path / "raw"
    dest.mkdir()
    assert [p.name for p in safe_extract(archive, dest)] == ["bureau.csv"]


def test_safe_extract_rejects_zip_slip(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../evil.csv", "x")
    dest = tmp_path / "raw"
    dest.mkdir()
    with pytest.raises(ValueError, match="hors destination"):
        safe_extract(archive, dest)
    assert not (tmp_path / "evil.csv").exists()


def test_build_manifest(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    manifest = json.loads(build_manifest(tmp_path).read_text(encoding="utf-8"))
    assert list(manifest) == ["a.csv"]
    assert manifest["a.csv"]["sha256"] == sha256_file(tmp_path / "a.csv")
    assert (tmp_path / MANIFEST_NAME).is_file()


def test_build_manifest_requires_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_manifest(tmp_path)


class _FakeApi:
    """Double du client Kaggle : pas de réseau en test."""

    authenticated = True

    def authenticate(self) -> None:
        if not self.authenticated:
            raise SystemExit(1)

    def competition_download_files(self, competition: str, path: str, **_: object) -> None:
        self._write_zip(Path(path) / f"{competition}.zip")

    def dataset_download_files(self, dataset: str, path: str, **_: object) -> None:
        self._write_zip(Path(path) / f"{dataset.split('/')[-1]}.zip")

    @staticmethod
    def _write_zip(archive: Path) -> None:
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("application_train.csv", "SK_ID_CURR,TARGET\n1,0\n")


@pytest.fixture
def fake_kaggle(monkeypatch: pytest.MonkeyPatch) -> type[_FakeApi]:
    fake_module = types.ModuleType("kaggle.api.kaggle_api_extended")
    fake_module.KaggleApi = _FakeApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", fake_module)
    return _FakeApi


@pytest.mark.parametrize(
    ("source", "ref"),
    [("competition", "home-credit-default-risk"), ("dataset", "owner/home-credit-copy")],
)
def test_download_kaggle(
    tmp_path: Path, fake_kaggle: type[_FakeApi], source: str, ref: str
) -> None:
    files = download_kaggle(source, ref, tmp_path / "raw")  # type: ignore[arg-type]
    assert [p.name for p in files] == ["application_train.csv"]


def test_verify_sizes(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_bytes(b"12345")
    verify_sizes(tmp_path, {"a.csv": 5})
    with pytest.raises(ValueError, match="4 attendus"):
        verify_sizes(tmp_path, {"a.csv": 4})
    with pytest.raises(ValueError, match="absent"):
        verify_sizes(tmp_path, {"b.csv": 1})


def test_download_without_credentials_raises_clear_error(
    tmp_path: Path, fake_kaggle: type[_FakeApi], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fake_kaggle, "authenticated", False)
    with pytest.raises(RuntimeError, match="Identifiants Kaggle"):
        download_kaggle("competition", "home-credit-default-risk", tmp_path / "raw")


def test_download_forbidden_explains_rules(
    tmp_path: Path, fake_kaggle: type[_FakeApi], monkeypatch: pytest.MonkeyPatch
) -> None:
    import requests

    def _forbidden(self: _FakeApi, competition: str, path: str, **_: object) -> None:
        response = requests.Response()
        response.status_code = 403
        raise requests.HTTPError("403 Forbidden", response=response)

    monkeypatch.setattr(fake_kaggle, "competition_download_files", _forbidden)
    with pytest.raises(PermissionError, match="accepter"):
        download_kaggle("competition", "home-credit-default-risk", tmp_path / "raw")
