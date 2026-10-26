"""Explicabilité : motifs de refus (reason codes) et contributions SHAP.

**Motifs du champion : méthode des points perdus.** Pour chaque variable, l'écart
entre le maximum de points possible et les points obtenus mesure ce que le client
« perd » sur ce critère. Les 3 plus gros écarts donnent les 3 motifs. C'est la
méthode de référence des scorecards : exacte (le score est une somme de points),
stable, et vérifiable à la main sur la grille publiée.

**Challenger : SHAP (TreeExplainer).** Contributions additives exactes à la
log-cote du booster : les 3 contributions les plus défavorables donnent les motifs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import yaml


@dataclass(frozen=True)
class ReasonCode:
    """Motif associé à une variable."""

    code: str
    label: str


def load_reason_codes(path: Path) -> dict[str, ReasonCode]:
    """Catalogue ``configs/reason_codes.yaml``."""
    content = yaml.safe_load(path.read_text(encoding="utf-8"))["reason_codes"]
    return {f: ReasonCode(v["code"], v["label"]) for f, v in content.items()}


def max_points(model: Any) -> np.ndarray:
    """Points maximaux atteignables pour chaque variable de la scorecard."""
    table = model.scorecard_table()
    return np.array([table.loc[table["feature"] == f, "points"].max() for f in model.features])


def scorecard_reasons(
    model: Any,
    df: pl.DataFrame | None,
    catalogue: dict[str, ReasonCode],
    top: int = 3,
    points: np.ndarray | None = None,
    best: np.ndarray | None = None,
    exclude: frozenset[str] = frozenset(),
) -> list[list[dict[str, Any]]]:
    """Top ``top`` motifs par demande (points perdus décroissants ; 0 point perdu = pas de motif).

    ``points`` (matrice déjà calculée) et ``best`` (points maximaux) évitent de recalculer
    les WOE et la grille : le service de scoring les fournit pour tenir sa latence.
    ``exclude`` écarte des variables des motifs (ex. scores externes, sur lesquels le
    client ne peut pas agir : Phase 9, P9-3).
    """
    if points is None:
        assert df is not None
        points = model.points_matrix(df)
    best = max_points(model) if best is None else best
    shortfall = best[None, :] - points
    eligible = np.array([f not in exclude for f in model.features])
    out = []
    for row in shortfall:
        order = [j for j in np.argsort(-row, kind="stable") if eligible[j]][:top]
        out.append(
            [
                {
                    "feature": model.features[j],
                    "code": catalogue[model.features[j]].code,
                    "label": catalogue[model.features[j]].label,
                    "points_lost": float(row[j]),
                }
                for j in order
                if row[j] > 0
            ]
        )
    return out


def shap_values(model: Any, df: pl.DataFrame) -> np.ndarray:
    """Contributions SHAP (log-cote) du challenger, une colonne par variable."""
    import shap

    explainer = shap.TreeExplainer(model.booster)
    values = explainer.shap_values(model.frame(df))
    return np.asarray(values[1] if isinstance(values, list) else values)


def global_importance(values: np.ndarray, features: list[str]) -> pd.DataFrame:
    """Importance globale : moyenne des |SHAP|, part du total."""
    mean_abs = np.abs(values).mean(axis=0)
    out = pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs})
    out["share"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def reason_stability(
    reasons_a: list[list[dict[str, Any]]], reasons_b: list[list[dict[str, Any]]]
) -> float:
    """Part des demandes dont le premier motif est identique entre deux méthodes."""
    same = [
        bool(a and b and a[0]["feature"] == b[0]["feature"])
        for a, b in zip(reasons_a, reasons_b, strict=True)
    ]
    return float(np.mean(same))
