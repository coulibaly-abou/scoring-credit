"""Enveloppe ``mlflow.pyfunc`` du service : le modèle enregistré embarque le bundle entier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from mlflow.pyfunc import PythonModel  # type: ignore[attr-defined]


class ScorecardPyfunc(PythonModel):
    """``predict`` reçoit une table de demandes et renvoie score, PD, classe, décision, motifs."""

    def load_context(self, context: Any) -> None:
        """Charge le bundle copié dans les artefacts du modèle."""
        from scoring.serving.service import ScoringService

        self.service = ScoringService.load(Path(context.artifacts["bundle"]))

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> pd.DataFrame:
        """Scoring d'un lot (les NaN pandas deviennent des manquants)."""
        records = model_input.astype(object).where(model_input.notna(), None).to_dict("records")
        return pd.DataFrame(self.service.score(records))
