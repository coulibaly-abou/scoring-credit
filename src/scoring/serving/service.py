"""Service de scoring : une demande en entrée, une décision explicable en sortie.

Le service est indépendant de l'API (testable seul, réutilisé par la démo
Streamlit). Il charge un **bundle** figé qui contient tout ce qui détermine la
décision : modèle, classes de risque, cut-off, bande d'étude manuelle, motifs.
Le calcul des variables à partir des tables brutes (bureau, historique) est fait
en amont par ``scoring.features`` : le service reçoit les 18 attributs du modèle.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl

from scoring.explain import ReasonCode, max_points, scorecard_reasons

logger = logging.getLogger(__name__)

DECISION_ACCEPT, DECISION_REVIEW, DECISION_REFUSE = "accepté", "étude manuelle", "refusé"


@dataclass
class ScoringService:
    """Scorecard champion et règles de décision figées."""

    model: Any
    metadata: dict[str, Any]
    reason_codes: dict[str, ReasonCode]
    best_points: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Précalcule les points maximaux par critère (la grille complète est coûteuse)."""
        self.best_points = max_points(self.model)

    @classmethod
    def load(cls, bundle_dir: Path) -> ScoringService:
        """Charge un bundle produit par ``scoring.serving.bundle.build_bundle``."""
        metadata = json.loads((bundle_dir / "metadata.json").read_text("utf-8"))
        codes = {f: ReasonCode(v["code"], v["label"]) for f, v in metadata["reason_codes"].items()}
        return cls(joblib.load(bundle_dir / "model.joblib"), metadata, codes)

    @property
    def features(self) -> list[str]:
        """Attributs attendus en entrée."""
        return list(self.model.features)

    def frame(self, applications: list[dict[str, Any]]) -> pl.DataFrame:
        """Table typée des attributs attendus (absent = manquant)."""
        schema = self.metadata["input_schema"]
        columns = {
            f: pl.Series(
                f,
                [a.get(f) for a in applications],
                dtype=pl.String if schema[f] == "categorical" else pl.Float64,
            )
            for f in self.features
        }
        return pl.DataFrame(columns)

    def points(self, applications: list[dict[str, Any]]) -> list[dict[str, int]]:
        """Points obtenus sur chaque critère (détail de la grille, pour l'affichage)."""
        matrix = self.model.points_matrix(self.frame(applications))
        return [dict(zip(self.features, map(int, row), strict=True)) for row in matrix]

    def grade(self, score: np.ndarray) -> np.ndarray:
        """Classe de risque (1 = meilleur) à partir des bornes figées."""
        edges = np.asarray(self.metadata["grade_edges"], dtype=float)
        return len(edges) + 1 - np.searchsorted(edges, score, side="right")

    def decide(self, pd_hat: np.ndarray) -> list[str]:
        """Acceptation sous le cut-off ; étude manuelle juste au-dessus ; refus au-delà."""
        cutoff = self.metadata["cutoff_pd"]
        review = cutoff * (1 + self.metadata["manual_review_relative_band"])
        return [
            DECISION_ACCEPT if p <= cutoff else DECISION_REVIEW if p <= review else DECISION_REFUSE
            for p in pd_hat
        ]

    def score(self, applications: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score, PD, classe, décision et 3 motifs principaux pour chaque demande."""
        # Une seule transformation WOE par requête : points -> score -> PD -> motifs.
        points = self.model.points_matrix(self.frame(applications))
        score = points.sum(axis=1)
        pd_hat = np.asarray(self.model.calibrator.predict(score))
        grades = self.grade(score)
        decisions = self.decide(pd_hat)
        reasons = scorecard_reasons(
            self.model, None, self.reason_codes, points=points, best=self.best_points
        )
        external = frozenset(self.metadata.get("external_score_features", []))
        actionable = scorecard_reasons(
            self.model,
            None,
            self.reason_codes,
            points=points,
            best=self.best_points,
            exclude=external,
        )
        results = []
        for i, app in enumerate(applications):
            result = {
                "application_id": app.get("application_id"),
                "score": int(score[i]),
                "pd": float(pd_hat[i]),
                "grade": int(grades[i]),
                "grade_pd": float(self.metadata["grade_pd"][str(int(grades[i]))]),
                "decision": decisions[i],
                # Motifs fournis pour toute décision non acceptée (droit à l'explication).
                "reason_codes": [] if decisions[i] == DECISION_ACCEPT else reasons[i],
                # Motifs sur lesquels le client peut agir (hors scores externes, P9-3).
                "reason_codes_actionable": (
                    [] if decisions[i] == DECISION_ACCEPT else actionable[i]
                ),
                "model_version": self.metadata["model_version"],
            }
            results.append(result)
            # Journal d'inférence (AI Act art. 12) : pas de données personnelles hors identifiant.
            logger.info(
                json.dumps(
                    {
                        "event": "score",
                        "application_id": result["application_id"],
                        "model_version": result["model_version"],
                        "score": result["score"],
                        "grade": result["grade"],
                        "decision": result["decision"],
                    },
                    ensure_ascii=False,
                )
            )
        return results
