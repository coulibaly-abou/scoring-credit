"""Rapport de dérive Evidently : population de développement vs nouvelle population.

Complète le monitoring maison (``scoring.monitoring``, seuils métier, recommandation)
par un rapport HTML interactif, lisible sans code par un analyste.

Exécuté dans un environnement **isolé** : Evidently 0.7 ne supporte pas pandas 3,
version utilisée par le projet. Plutôt que de rétrograder pandas pour tout le
projet (et risquer de modifier les résultats), le rapport tourne à part :

    uv run --isolated --no-project --with "evidently==0.7.23" --with "pandas<3" \
        --with pyarrow python scripts/evidently_report.py

Le script ne lit que des fichiers (Parquet, résumé de sélection) : il n'importe pas
le package ``scoring`` et n'a donc aucune dépendance à son environnement.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Écrit ``reports/monitoring/evidently_drift.html`` et un résumé JSON."""
    features = json.loads((ROOT / "reports" / "selection" / "summary.json").read_text("utf-8"))[
        "selected"
    ]
    processed = ROOT / "data" / "processed"
    reference = pd.read_parquet(processed / "features_train.parquet", columns=features)
    current = pd.read_parquet(processed / "features_test.parquet", columns=features)
    categorical = [
        c for c in features if reference[c].dtype == object or str(reference[c].dtype) == "string"
    ]
    numerical = [c for c in features if c not in categorical]
    definition = DataDefinition(numerical_columns=numerical, categorical_columns=categorical)

    snapshot = Report([DataDriftPreset()]).run(
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
        current_data=Dataset.from_pandas(current, data_definition=definition),
    )
    out = ROOT / "reports" / "monitoring"
    out.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out / "evidently_drift.html"))

    summary = {"n_reference": len(reference), "n_current": len(current), "metrics": []}
    for metric in snapshot.dict().get("metrics", []):
        summary["metrics"].append(
            {
                "metric": str(metric.get("metric_name", metric.get("metric_id"))),
                "value": metric.get("value"),
            }
        )
    (out / "evidently_summary.json").write_text(
        json.dumps(summary, indent=2, default=str, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Rapport Evidently : {out / 'evidently_drift.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
