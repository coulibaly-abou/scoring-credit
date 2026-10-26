"""Démo métier : simuler une demande et lire la décision, le score et ses motifs.

Lancement : ``uv run streamlit run app/streamlit_app.py``. La démo appelle le même
``ScoringService`` que l'API : ce qui est affiché est exactement ce que la
production décide. Aucune logique de scoring ici, uniquement de l'affichage.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from scoring.serving.schemas import Education, IncomeType, Occupation
from scoring.serving.service import DECISION_ACCEPT, DECISION_REVIEW, ScoringService

BUNDLE = Path(os.environ.get("SCORING_BUNDLE", "artifacts/bundle"))
STATUS_ICON = {DECISION_ACCEPT: "✅", DECISION_REVIEW: "🟠", "refusé": "⛔"}


@st.cache_resource
def load_service() -> ScoringService:
    """Bundle chargé une fois par session serveur."""
    return ScoringService.load(BUNDLE)


def _optional(
    label: str, default: float, low: float, high: float, step: float, help_: str
) -> float | None:
    known = st.checkbox(f"{label} connu", value=True, key=f"known_{label}")
    if not known:
        return None
    return st.slider(label, low, high, default, step, help=help_)


st.set_page_config(page_title="Scoring PD d'octroi", page_icon="📊", layout="wide")
service = load_service()
meta = service.metadata
st.title("Scoring de crédit à la consommation")
st.caption(
    f"Modèle `{meta['model_version']}` · Gini test {meta['test_gini']:.3f} · "
    f"cut-off PD {meta['cutoff_pd']:.2%} · étude manuelle jusqu'à "
    f"{meta['cutoff_pd'] * (1 + meta['manual_review_relative_band']):.2%}"
)

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Demande")
    with st.expander("Formulaire", expanded=True):
        income = st.selectbox("Nature des revenus", IncomeType.__args__, index=7)
        education = st.selectbox("Formation", Education.__args__, index=4)
        occupation = st.selectbox(
            "Profession",
            (None, *Occupation.__args__),
            index=0,
            format_func=lambda v: "Non renseignée" if v is None else v,
        )
        years = st.slider("Ancienneté dans l'emploi (années)", 0.0, 40.0, 4.0, 0.5)
        goods_credit = st.slider("Prix du bien / montant du crédit", 0.5, 1.2, 0.9, 0.01)
        annuity_credit = st.slider("Annuité / montant du crédit", 0.03, 0.12, 0.05, 0.001)
        car_age = _optional("Âge du véhicule", 8.0, 0.0, 40.0, 1.0, "Décochez si pas de véhicule")
    with st.expander("Scores externes", expanded=True):
        ext = {
            f"EXT_SOURCE_{i}": _optional(f"Score externe {i}", 0.5, 0.0, 1.0, 0.01, "")
            for i in (1, 2, 3)
        }
    with st.expander("Historique de crédit"):
        dpd = _optional("Retard max. 12 mois (jours)", 0.0, 0.0, 60.0, 1.0, "")
        late = _optional("Part d'échéances en retard", 0.05, 0.0, 1.0, 0.01, "")
        cc = _optional("Utilisation carte 12 mois", 0.3, 0.0, 1.5, 0.01, "")
        refused = _optional("Part de demandes refusées", 0.0, 0.0, 1.0, 0.05, "")
        asked = _optional("Demandé / accordé", 1.0, 0.5, 1.5, 0.01, "")
        prev_amt = _optional(
            "Montant moyen des crédits passés", 200000.0, 0.0, 1500000.0, 10000.0, ""
        )
        bur_debt = _optional("Encours / montant initial (bureau)", 0.5, 0.0, 1.0, 0.01, "")
        bur_active = _optional("Part de crédits bureau actifs", 0.4, 0.0, 1.0, 0.05, "")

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
    st.subheader("Décision")
    st.markdown(f"## {STATUS_ICON[result['decision']]} {result['decision'].capitalize()}")
    a, b, c = st.columns(3)
    a.metric("Score", result["score"])
    b.metric("PD à 12 mois", f"{result['pd']:.2%}")
    c.metric("Classe de risque", f"{result['grade']} / {len(meta['grade_edges']) + 1}")
    if result["reason_codes"]:
        st.markdown("**Principaux motifs** (communicables au client)")
        for r in result["reason_codes"]:
            st.markdown(
                f"- `{r['code']}` {r['label']} — {r['points_lost']:.0f} points en dessous du maximum"
            )
        if result["reason_codes_actionable"]:
            st.markdown("**Leviers d'amélioration** (hors scores externes, le client peut agir)")
            for r in result["reason_codes_actionable"]:
                st.markdown(f"- `{r['code']}` {r['label']} — {r['points_lost']:.0f} points")
    else:
        st.success("Demande sous le seuil de risque : aucun motif défavorable à communiquer.")

    st.markdown("**Détail des points par critère**")
    [points] = service.points([application])
    detail = pd.DataFrame({"Critère": list(points), "Points": list(points.values())})
    st.dataframe(detail.sort_values("Points"), hide_index=True, width="stretch")
    st.caption(
        "Le score est la somme des points ; 20 points de plus divisent environ par deux "
        "la cote de défaut. Décision automatique uniquement en acceptation : tout refus "
        "proche du seuil est orienté vers un analyste (contrôle humain)."
    )
