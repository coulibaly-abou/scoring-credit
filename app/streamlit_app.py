"""Démo métier : simuler une demande et lire la décision, le score et ses motifs.

Lancement : ``uv run streamlit run app/streamlit_app.py``. La démo appelle le même
``ScoringService`` que l'API : ce qui est affiché est exactement ce que la
production décide. Aucune logique de scoring ici, uniquement de l'affichage.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# Hébergement (Streamlit Community Cloud) : le package n'y est pas installé, on lit src/.
sys.path.insert(0, str(ROOT / "src"))

from scoring.serving.schemas import Education, IncomeType, Occupation  # noqa: E402
from scoring.serving.service import (  # noqa: E402
    DECISION_ACCEPT,
    DECISION_REVIEW,
    ScoringService,
)

BUNDLE = Path(os.environ.get("SCORING_BUNDLE", ROOT / "artifacts" / "bundle"))

# Les modalités du modèle sont en anglais (données sources) : on les traduit à l'écran.
INCOME_FR = {
    "Working": "Salarié du privé",
    "State servant": "Fonctionnaire",
    "Commercial associate": "Commerçant / indépendant",
    "Businessman": "Chef d'entreprise",
    "Pensioner": "Retraité",
    "Student": "Étudiant",
    "Maternity leave": "Congé maternité",
    "Unemployed": "Sans emploi",
}
EDUCATION_FR = {
    "Lower secondary": "Collège",
    "Secondary / secondary special": "Lycée / CAP-BEP",
    "Incomplete higher": "Études supérieures non terminées",
    "Higher education": "Diplôme du supérieur",
    "Academic degree": "Doctorat",
}
OCCUPATION_FR = {
    "Accountants": "Comptable",
    "Cleaning staff": "Agent d'entretien",
    "Cooking staff": "Cuisinier",
    "Core staff": "Employé de bureau",
    "Drivers": "Chauffeur",
    "HR staff": "Ressources humaines",
    "High skill tech staff": "Technicien qualifié",
    "IT staff": "Informatique",
    "Laborers": "Ouvrier",
    "Low-skill Laborers": "Manœuvre",
    "Managers": "Cadre / manager",
    "Medicine staff": "Professionnel de santé",
    "Private service staff": "Services à la personne",
    "Realty agents": "Agent immobilier",
    "Sales staff": "Commercial / vendeur",
    "Secretaries": "Secrétaire",
    "Security staff": "Agent de sécurité",
    "Waiters/barmen staff": "Serveur / barman",
}
CRITERIA_FR = {
    "EXT_SOURCE_1": "Note externe n°1",
    "EXT_SOURCE_2": "Note externe n°2",
    "EXT_SOURCE_3": "Note externe n°3",
    "INST_DPD_MAX_12M": "Retard maximal (12 mois)",
    "INST_LATE_SHARE": "Échéances payées en retard",
    "CC_UTIL_MEAN_12M": "Utilisation du crédit renouvelable",
    "PREV_REFUSED_SHARE": "Demandes déjà refusées",
    "PREV_ASKED_GRANTED_RATIO": "Montant demandé / accordé",
    "PREV_AMT_CREDIT_MEAN": "Montant moyen des crédits passés",
    "BUR_DEBT_RATIO_ACTIVE": "Encours chez d'autres prêteurs",
    "BUR_ACTIVE_SHARE": "Crédits en cours ailleurs",
    "APP_GOODS_CREDIT": "Prix du bien / crédit",
    "APP_ANNUITY_CREDIT": "Remboursement annuel / crédit",
    "DAYS_EMPLOYED": "Ancienneté dans l'emploi",
    "OCCUPATION_TYPE": "Profession",
    "NAME_INCOME_TYPE": "Situation professionnelle",
    "NAME_EDUCATION_TYPE": "Niveau d'études",
    "OWN_CAR_AGE": "Âge du véhicule",
}
VERDICT = {
    DECISION_ACCEPT: (
        "Accord",
        "#15803d",
        "#dcfce7",
        "Le dossier peut être accepté sans étude complémentaire.",
    ),
    DECISION_REVIEW: (
        "À étudier",
        "#b45309",
        "#fef3c7",
        "Dossier proche du seuil : il est transmis à un analyste avant toute réponse.",
    ),
    "refusé": (
        "Défavorable",
        "#b91c1c",
        "#fee2e2",
        "Le niveau de risque dépasse ce que la politique de crédit autorise.",
    ),
}
RISK_SCALE = 0.30  # borne droite de la jauge de risque

CSS = """
<style>
  #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
  [data-testid="stHeader"] {display: none;}
  .block-container {padding-top: 2.5rem; padding-bottom: 2rem; max-width: 1180px;}
  /* Sur téléphone, l'avis passe au-dessus du formulaire. */
  @media (max-width: 640px) {
    .block-container {padding-top: 1.5rem;}
    [data-testid="stHorizontalBlock"] {flex-direction: column-reverse;}
  }

  .hero {padding-bottom: 1.2rem; margin-bottom: 1.4rem; border-bottom: 1px solid #e5e7eb;}
  .hero .kicker {font-size: .75rem; font-weight: 600; letter-spacing: .12em;
                 text-transform: uppercase; color: #1f4e79;}
  .hero h1 {font-size: 2rem; font-weight: 650; margin: .3rem 0 .4rem; padding: 0; color: #0f172a;}
  .hero p {color: #475569; margin: 0; max-width: 720px; font-size: 1rem;}

  .section {font-size: .78rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
            color: #64748b; margin: 0 0 .6rem;}

  .card {background: #fff; border: 1px solid #e5e7eb; border-radius: 12px; padding: 1.4rem 1.5rem;
         box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 4px 16px rgba(15,23,42,.04);
         margin-bottom: 1rem;}
  .pill {display: inline-block; font-size: .8rem; font-weight: 600; padding: .25rem .75rem;
         border-radius: 999px;}
  .verdict-text {color: #475569; font-size: .95rem; margin: .7rem 0 1.2rem;}

  .kpis {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem;
         border-top: 1px solid #f1f5f9; padding-top: 1.1rem;}
  .kpi .v {font-size: 1.7rem; font-weight: 650; color: #0f172a; line-height: 1.1;
           font-variant-numeric: tabular-nums;}
  .kpi .v small {font-size: 1rem; color: #94a3b8; font-weight: 500;}
  .kpi .l {font-size: .8rem; color: #64748b; margin-top: .25rem;}

  .gauge {margin-top: 1.4rem;}
  .gauge .track {height: 8px; border-radius: 999px; overflow: hidden; display: flex;}
  .gauge .marker {position: relative; height: 0;}
  .gauge .marker div {position: absolute; top: -14px; width: 3px; height: 20px;
                      background: #0f172a; border-radius: 2px; transform: translateX(-50%);}
  .gauge .ticks {display: flex; justify-content: space-between; font-size: .72rem;
                 color: #94a3b8; margin-top: .5rem;}

  .reason {display: flex; justify-content: space-between; gap: 1rem; padding: .65rem 0;
           border-bottom: 1px solid #f1f5f9; font-size: .93rem; color: #1e293b;}
  .reason:last-child {border-bottom: none; padding-bottom: 0;}
  .reason .pts {color: #64748b; white-space: nowrap; font-size: .85rem;}
  .ok {color: #475569; font-size: .93rem; margin: 0;}

  .foot {color: #94a3b8; font-size: .78rem; margin-top: 2rem; padding-top: 1rem;
         border-top: 1px solid #e5e7eb;}
</style>
"""


@st.cache_resource
def load_service() -> ScoringService:
    """Bundle chargé une fois par session serveur."""
    return ScoringService.load(BUNDLE)


def _optional(
    label: str,
    default: float,
    low: float,
    high: float,
    step: float,
    fmt: str,
    scale: float = 1.0,
) -> float | None:
    """Champ facultatif : décoché, la valeur est transmise comme absente.

    ``scale`` convertit l'unité affichée (ex. %) vers celle attendue par le modèle.
    """
    if not st.checkbox(label, value=True, key=f"known_{label}"):
        return None
    value = st.slider(
        label, low, high, default, step, format=fmt, label_visibility="collapsed", key=label
    )
    return value * scale


def _pct(x: float) -> str:
    return f"{x:.1%}".replace(".", ",")


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _reasons_card(title: str, reasons: list[dict]) -> str:
    rows = "".join(
        f"<div class='reason'><span>{r['label']}</span>"
        f"<span class='pts'>−{r['points_lost']:.0f} pts</span></div>"
        for r in reasons
    )
    return f"<div class='card'><div class='section'>{title}</div>{rows}</div>"


st.set_page_config(page_title="Étude de crédit", layout="wide")
_html(CSS)
service = load_service()
meta = service.metadata
cutoff = meta["cutoff_pd"]
review = cutoff * (1 + meta["manual_review_relative_band"])

_html(
    "<div class='hero'><div class='kicker'>Scoring de crédit à la consommation</div>"
    "<h1>Étude d'une demande de crédit</h1>"
    "<p>Renseignez le profil du demandeur : l'avis, le score et les motifs se mettent à jour "
    "instantanément. Un champ décoché est traité comme une information non disponible.</p></div>"
)

left, right = st.columns([5, 6], gap="large")
with left:
    _html("<div class='section'>Dossier du demandeur</div>")
    with st.container(border=True):
        tab_client, tab_ext, tab_hist = st.tabs(["Profil", "Notes externes", "Historique"])
        with tab_client:
            income = st.selectbox(
                "Situation professionnelle",
                IncomeType.__args__,
                index=IncomeType.__args__.index("Working"),
                format_func=INCOME_FR.get,
            )
            occupation = st.selectbox(
                "Profession",
                (None, *Occupation.__args__),
                format_func=lambda v: "Non précisée" if v is None else OCCUPATION_FR[v],
            )
            education = st.selectbox(
                "Niveau d'études",
                Education.__args__,
                index=Education.__args__.index("Secondary / secondary special"),
                format_func=EDUCATION_FR.get,
            )
            if income == "Pensioner":
                years = 0.0
                st.caption("Ancienneté dans l'emploi : sans objet pour un retraité.")
            else:
                years = st.slider(
                    "Ancienneté dans l'emploi", 0.0, 40.0, 4.0, 0.5, format="%.1f ans"
                )
            goods_credit = (
                st.slider(
                    "Prix du bien / montant emprunté",
                    50,
                    120,
                    90,
                    1,
                    format="%d %%",
                    help="En dessous de 100 %, une partie du crédit finance des frais ou des "
                    "assurances.",
                )
                / 100
            )
            annuity_credit = (
                st.slider(
                    "Remboursement annuel / montant emprunté",
                    3.0,
                    12.0,
                    5.0,
                    0.1,
                    format="%.1f %%",
                    help="Plus la valeur est faible, plus le crédit est long.",
                )
                / 100
            )
            car_age = _optional("Possède un véhicule", 8, 0, 40, 1, "%d ans")
        with tab_ext:
            st.caption("Notes de solvabilité fournies par des organismes extérieurs (0 à 100).")
            ext = {
                f"EXT_SOURCE_{i}": _optional(f"Note externe n°{i}", 50, 0, 100, 1, "%d / 100", 0.01)
                for i in (1, 2, 3)
            }
        with tab_hist:
            st.caption("Décochez un champ si le demandeur n'a pas d'historique sur ce point.")
            dpd = _optional("Retard le plus long sur 12 mois", 0, 0, 60, 1, "%d jours")
            late = _optional("Échéances payées en retard", 5, 0, 100, 1, "%d %%", 0.01)
            cc = _optional("Utilisation du crédit renouvelable", 30, 0, 150, 1, "%d %%", 0.01)
            refused = _optional("Demandes précédentes refusées", 0, 0, 100, 5, "%d %%", 0.01)
            asked = _optional("Montant demandé / montant accordé", 100, 50, 150, 1, "%d %%", 0.01)
            prev_amt = _optional(
                "Montant moyen des crédits passés", 200_000, 0, 1_500_000, 10_000, "%d"
            )
            bur_debt = _optional("Reste dû chez d'autres prêteurs", 50, 0, 100, 1, "%d %%", 0.01)
            bur_active = _optional("Crédits encore en cours ailleurs", 40, 0, 100, 5, "%d %%", 0.01)

application = {
    "application_id": "demo",
    "NAME_INCOME_TYPE": income,
    "NAME_EDUCATION_TYPE": education,
    "OCCUPATION_TYPE": occupation,
    "DAYS_EMPLOYED": -years * 365.25 if income != "Pensioner" else None,
    "APP_GOODS_CREDIT": goods_credit,
    "APP_ANNUITY_CREDIT": annuity_credit,
    "OWN_CAR_AGE": car_age,
    **ext,
    "INST_DPD_MAX_12M": dpd,
    "INST_LATE_SHARE": late,
    "CC_UTIL_MEAN_12M": cc,
    "PREV_REFUSED_SHARE": refused,
    "PREV_ASKED_GRANTED_RATIO": asked,
    "PREV_AMT_CREDIT_MEAN": prev_amt,
    "BUR_DEBT_RATIO_ACTIVE": bur_debt,
    "BUR_ACTIVE_SHARE": bur_active,
}
[result] = service.score([application])

with right:
    title, color, bg, text = VERDICT[result["decision"]]
    n_grades = len(meta["grade_edges"]) + 1
    pos = min(result["pd"], RISK_SCALE) / RISK_SCALE * 100
    w_ok = cutoff / RISK_SCALE * 100
    w_rev = (review - cutoff) / RISK_SCALE * 100
    _html("<div class='section'>Avis sur le dossier</div>")
    _html(
        "<div class='card'>"
        f"<span class='pill' style='color:{color};background:{bg}'>{title}</span>"
        f"<div class='verdict-text'>{text}</div>"
        "<div class='kpis'>"
        f"<div class='kpi'><div class='v'>{result['score']}</div><div class='l'>Score</div></div>"
        f"<div class='kpi'><div class='v'>{_pct(result['pd'])}</div>"
        "<div class='l'>Risque de défaut à 1 an</div></div>"
        f"<div class='kpi'><div class='v'>{result['grade']}<small> / {n_grades}</small></div>"
        "<div class='l'>Classe de risque</div></div>"
        "</div>"
        "<div class='gauge'><div class='track'>"
        f"<div style='width:{w_ok:.1f}%;background:#bbf7d0'></div>"
        f"<div style='width:{w_rev:.1f}%;background:#fde68a'></div>"
        "<div style='flex:1;background:#fecaca'></div></div>"
        f"<div class='marker'><div style='left:{pos:.1f}%'></div></div>"
        f"<div class='ticks'><span>0 %</span><span>Accord jusqu'à {_pct(cutoff)}</span>"
        f"<span>Étude jusqu'à {_pct(review)}</span><span>{RISK_SCALE:.0%} et plus</span></div>"
        "</div></div>"
    )

    if result["reason_codes"]:
        _html(_reasons_card("Ce qui pèse sur le dossier", result["reason_codes"]))
        if result["reason_codes_actionable"]:
            _html(
                _reasons_card(
                    "Leviers d'amélioration pour le demandeur", result["reason_codes_actionable"]
                )
            )
    else:
        _html(
            "<div class='card'><div class='section'>Motifs</div><p class='ok'>Aucun motif "
            "défavorable : le risque estimé reste sous le seuil d'accord.</p></div>"
        )

    with st.expander("Détail des points par critère"):
        [points] = service.points([application])
        detail = pd.DataFrame(
            {"Critère": [CRITERIA_FR.get(k, k) for k in points], "Points": list(points.values())}
        ).sort_values("Points")
        st.dataframe(
            detail,
            hide_index=True,
            width="stretch",
            column_config={
                "Points": st.column_config.ProgressColumn(
                    "Points", format="%d", min_value=0, max_value=int(detail["Points"].max())
                )
            },
        )
        st.caption(
            "Le score est la somme de ces points. Vingt points de plus divisent environ "
            "par deux le risque de défaut."
        )

_html(
    "<div class='foot'>Grille de score (régression logistique sur variables discrétisées), "
    "calibrée et validée hors échantillon. Aucun refus n'est automatique : tout dossier "
    f"au-delà du seuil est relu par un analyste. Version {meta['model_version']}.</div>"
)
