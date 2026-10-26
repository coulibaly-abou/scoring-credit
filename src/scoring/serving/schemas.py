"""Contrats d'entrée et de sortie de l'API (Pydantic).

Un attribut absent ou ``null`` est **légitime** pour les variables issues de
l'historique (pas de crédit au bureau, pas de carte...) : il tombe dans la classe
« manquant » de la grille, dont le risque a été mesuré. Les variables du formulaire
de demande sont en revanche obligatoires. Les bornes refusent les valeurs
physiquement impossibles (part > 1, ancienneté positive) : mieux vaut une erreur
422 explicite qu'un score calculé sur une donnée corrompue.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Occupation = Literal[
    "Accountants",
    "Cleaning staff",
    "Cooking staff",
    "Core staff",
    "Drivers",
    "HR staff",
    "High skill tech staff",
    "IT staff",
    "Laborers",
    "Low-skill Laborers",
    "Managers",
    "Medicine staff",
    "Private service staff",
    "Realty agents",
    "Sales staff",
    "Secretaries",
    "Security staff",
    "Waiters/barmen staff",
]
IncomeType = Literal[
    "Businessman",
    "Commercial associate",
    "Maternity leave",
    "Pensioner",
    "State servant",
    "Student",
    "Unemployed",
    "Working",
]
Education = Literal[
    "Academic degree",
    "Higher education",
    "Incomplete higher",
    "Lower secondary",
    "Secondary / secondary special",
]
Share = Field(default=None, ge=0.0, le=1.0)


class Application(BaseModel):
    """Attributs d'une demande, calculés en amont par ``scoring.features``."""

    model_config = ConfigDict(extra="forbid")

    application_id: str | None = Field(
        default=None, max_length=64, description="Identifiant opaque"
    )
    # Formulaire de demande (obligatoires).
    APP_GOODS_CREDIT: float = Field(gt=0.0, le=20.0, description="Prix du bien / montant du crédit")
    APP_ANNUITY_CREDIT: float = Field(gt=0.0, le=1.0, description="Annuité / montant du crédit")
    NAME_INCOME_TYPE: IncomeType
    NAME_EDUCATION_TYPE: Education
    # Profil (facultatifs).
    OCCUPATION_TYPE: Occupation | None = None
    DAYS_EMPLOYED: float | None = Field(
        default=None, le=0.0, description="Ancienneté (jours, négatif)"
    )
    OWN_CAR_AGE: float | None = Field(default=None, ge=0.0, le=100.0)
    # Scores externes (facultatifs).
    EXT_SOURCE_1: float | None = Share
    EXT_SOURCE_2: float | None = Share
    EXT_SOURCE_3: float | None = Share
    # Historique de crédit (facultatifs : absent = pas d'historique).
    INST_DPD_MAX_12M: float | None = Field(default=None, ge=0.0, le=10000.0)
    INST_LATE_SHARE: float | None = Share
    CC_UTIL_MEAN_12M: float | None = Field(default=None, ge=0.0, le=100.0)
    PREV_REFUSED_SHARE: float | None = Share
    PREV_ASKED_GRANTED_RATIO: float | None = Field(default=None, ge=0.0, le=100.0)
    PREV_AMT_CREDIT_MEAN: float | None = Field(default=None, ge=0.0)
    BUR_DEBT_RATIO_ACTIVE: float | None = Field(default=None, ge=-1000.0, le=1000.0)
    BUR_ACTIVE_SHARE: float | None = Share


class Reason(BaseModel):
    """Motif d'une décision non favorable."""

    feature: str
    code: str
    label: str
    points_lost: float


class ScoreResult(BaseModel):
    """Résultat de scoring d'une demande."""

    application_id: str | None
    score: int
    pd: float = Field(description="Probabilité de défaut calibrée (point-in-time)")
    grade: int = Field(description="Classe de risque (1 = meilleur)")
    grade_pd: float
    decision: Literal["accepté", "étude manuelle", "refusé"]
    reason_codes: list[Reason] = Field(description="3 principaux motifs, tous critères confondus")
    reason_codes_actionable: list[Reason] = Field(
        default_factory=list,
        description="3 principaux motifs hors scores externes : ceux sur lesquels le client peut agir",
    )
    model_version: str


class BatchRequest(BaseModel):
    """Lot de demandes."""

    applications: list[Application] = Field(min_length=1)


class ModelInfo(BaseModel):
    """Description du modèle servi."""

    model_version: str
    model_name: str
    features: list[str]
    cutoff_pd: float
    manual_review_relative_band: float
    n_grades: int
    test_gini: float
    created_at: str
    git_commit: str
