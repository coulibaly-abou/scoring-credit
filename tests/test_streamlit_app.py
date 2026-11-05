"""Démo Streamlit : chaque contrôle de l'interface, joué sans navigateur (AppTest).

L'application est exécutée sur le bundle synthétique de ``test_serving`` : la CI n'a
pas accès au modèle entraîné sur les données Kaggle (non redistribuables).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from test_serving import bundle  # noqa: F401  (fixture réutilisée)

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
VERDICTS = {"Accord", "À étudier", "Défavorable"}
EXTERNAL = [f"Note externe n°{i}" for i in (1, 2, 3)]
HISTORY = [
    "Retard le plus long sur 12 mois",
    "Échéances payées en retard",
    "Utilisation du crédit renouvelable",
    "Demandes précédentes refusées",
    "Montant demandé / montant accordé",
    "Montant moyen des crédits passés",
    "Reste dû chez d'autres prêteurs",
    "Crédits encore en cours ailleurs",
]


@pytest.fixture
def app(bundle: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:  # noqa: F811
    monkeypatch.setenv("SCORING_BUNDLE", str(bundle))
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    yield at
    st.cache_resource.clear()


def _html(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def _verdict(at: AppTest) -> str:
    match = re.search(r"class='pill'[^>]*>([^<]+)<", _html(at))
    assert match, "badge d'avis absent"
    return match.group(1)


def _kpis(at: AppTest) -> list[str]:
    return re.findall(r"<div class='v'>([^<]+)", _html(at))


def _slider(at: AppTest, label: str):  # type: ignore[no-untyped-def]
    found = [s for s in at.slider if s.label == label]
    assert len(found) <= 1
    return found[0] if found else None


def _checkbox(at: AppTest, label: str):  # type: ignore[no-untyped-def]
    [box] = [c for c in at.checkbox if c.label == label]
    return box


def _select(at: AppTest, label: str):  # type: ignore[no-untyped-def]
    [box] = [s for s in at.selectbox if s.label == label]
    return box


def _rerun(at: AppTest) -> None:
    at.run()
    assert not at.exception, at.exception


def test_page_loads_with_verdict_and_kpis(app: AppTest) -> None:
    assert _verdict(app) in VERDICTS
    score, pd_text, grade = _kpis(app)
    assert score.isdigit()
    assert pd_text.endswith("%") and "," in pd_text  # format français
    assert grade.strip().isdigit()
    assert "Étude d'une demande de crédit" in _html(app)
    assert [t.label for t in app.tabs] == ["Profil", "Notes externes", "Historique"]


def test_every_slider_moves_within_bounds(app: AppTest) -> None:
    for slider in list(app.slider):
        label, low, high = slider.label, slider.min, slider.max
        for target in (low, high):
            _slider(app, label).set_value(target)
            _rerun(app)
            assert _slider(app, label).value == target, label
            assert _verdict(app) in VERDICTS


def test_slider_change_updates_score(app: AppTest) -> None:
    before = _kpis(app)
    for label in EXTERNAL:
        _slider(app, label).set_value(0)
    _rerun(app)
    assert _kpis(app) != before


def test_values_are_shown_with_units(app: AppTest) -> None:
    assert _slider(app, "Ancienneté dans l'emploi").proto.format == "%.1f ans"
    assert _slider(app, "Note externe n°1").proto.format == "%d / 100"
    assert _slider(app, "Retard le plus long sur 12 mois").proto.format == "%d jours"


def test_selectboxes_show_french_labels(app: AppTest) -> None:
    assert "Salarié du privé" in _select(app, "Situation professionnelle").options
    assert "Non précisée" in _select(app, "Profession").options
    assert "Diplôme du supérieur" in _select(app, "Niveau d'études").options
    for label, value in [
        ("Profession", "Managers"),
        ("Niveau d'études", "Higher education"),
        ("Situation professionnelle", "State servant"),
    ]:
        _select(app, label).set_value(value)
        _rerun(app)
        assert _select(app, label).value == value
        assert _verdict(app) in VERDICTS


def test_pensioner_hides_seniority_slider(app: AppTest) -> None:
    _select(app, "Situation professionnelle").set_value("Pensioner")
    _rerun(app)
    assert _slider(app, "Ancienneté dans l'emploi") is None
    assert any("sans objet pour un retraité" in c.value for c in app.caption)
    _select(app, "Situation professionnelle").set_value("Working")
    _rerun(app)
    assert _slider(app, "Ancienneté dans l'emploi") is not None


@pytest.mark.parametrize("label", ["Possède un véhicule", *EXTERNAL, *HISTORY])
def test_optional_field_can_be_unchecked_and_rechecked(app: AppTest, label: str) -> None:
    assert _slider(app, label) is not None
    _checkbox(app, label).uncheck()
    _rerun(app)
    assert _slider(app, label) is None
    assert _verdict(app) in VERDICTS
    _checkbox(app, label).check()
    _rerun(app)
    assert _slider(app, label) is not None


def test_all_fields_unknown_still_scores(app: AppTest) -> None:
    for label in ["Possède un véhicule", *EXTERNAL, *HISTORY]:
        _checkbox(app, label).uncheck()
    _rerun(app)
    assert _verdict(app) in VERDICTS


def test_risky_profile_is_unfavourable_with_reasons(app: AppTest) -> None:
    for label in EXTERNAL:
        _slider(app, label).set_value(0)
    for label in HISTORY:
        slider = _slider(app, label)
        risky_high = label not in {
            "Montant demandé / montant accordé",
            "Montant moyen des crédits passés",
        }
        slider.set_value(slider.max if risky_high else slider.min)
    _rerun(app)
    assert _verdict(app) == "Défavorable"
    html = _html(app)
    assert "Ce qui pèse sur le dossier" in html
    assert "Leviers d'amélioration pour le demandeur" in html
    assert html.count("class='reason'") >= 3


def test_safe_profile_is_accepted_without_reasons(app: AppTest) -> None:
    for label in EXTERNAL:
        _slider(app, label).set_value(100)
    for label in HISTORY:
        slider = _slider(app, label)
        safe_low = label not in {
            "Montant demandé / montant accordé",
            "Montant moyen des crédits passés",
        }
        slider.set_value(slider.min if safe_low else slider.max)
    _rerun(app)
    assert _verdict(app) == "Accord"
    assert "Aucun motif défavorable" in _html(app)


def test_points_detail_table(app: AppTest) -> None:
    [table] = app.dataframe
    df = table.value
    assert list(df.columns) == ["Critère", "Points"]
    assert len(df) == 18
    assert df["Points"].is_monotonic_increasing
    assert not df["Critère"].str.contains("_").any()  # aucun nom technique affiché
