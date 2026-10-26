"""Construit et exécute ``notebooks/00_presentation_resultats.ipynb``.

Le notebook ne contient **aucune logique métier** : il lit les rapports versionnés
(``reports/``) produits par la chaîne ``make`` et les présente phase par phase.
Il est généré par code pour rester reproductible et relu comme du code.

    uv run python scripts/build_presentation_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "00_presentation_resultats.ipynb"

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

CELLS = [
    md(
        "# Scoring PD d'octroi : présentation des résultats\n\n"
        "Ce notebook **ne calcule rien** : il relit les rapports versionnés produits par la "
        "chaîne `make` (`reports/`) et les présente dans l'ordre des phases. Toute la "
        "logique est dans `src/scoring/`, testée (133 tests). Détails dans `docs/`."
    ),
    code(
        "import json\nfrom pathlib import Path\n\nimport pandas as pd\nfrom IPython.display import Image, display\n\n"
        "R = Path('..') / 'reports'\npd.set_option('display.max_colwidth', 80)\n"
        "load = lambda p: json.loads((R / p).read_text(encoding='utf-8'))"
    ),
    md("## Phase 2 : données\n\nTable de modélisation, qualité, anti-fuite."),
    code(
        "target = load('eda/target_summary.json')\nquality = load('quality_report.json')\n"
        "print(f\"{target['n']:,} demandes, {target['n_bad']:,} défauts ({target['bad_rate']:.2%})\")\n"
        "pd.DataFrame(quality['point_in_time_violations']).T.fillna(0).astype(int)"
    ),
    md("## Phase 3 : validation\n\nDécoupage par personne et rupture de population."),
    code(
        "splits = load('splits_summary.json')\nshift = load('population_shift.json')\n"
        "display(pd.DataFrame(splits['splits']).set_index('split').round(4))\n"
        "print('Groupes à cheval sur deux blocs :', splits['groups_spanning_splits'])\n"
        "pd.DataFrame(shift).T.round(3)"
    ),
    md("## Phase 4 : sélection des variables"),
    code(
        "variables = pd.read_csv(R / 'selection' / 'variables.csv')\n"
        "display(variables['reason'].fillna('retenue').value_counts().head(8).to_frame('variables'))\n"
        "variables[variables['stepwise_rank'].notna()][['stepwise_rank', 'feature', 'iv', 'psi_new_population']].round(3)"
    ),
    md("## Phase 5 : scorecard champion\n\nCoefficients et extrait de la grille de points."),
    code(
        "coefs = pd.read_csv(R / 'scorecard' / 'coefficients.csv')\n"
        "grid = pd.read_csv(R / 'scorecard' / 'scorecard_table.csv')\n"
        "display(coefs[['feature', 'coef', 'std_err', 'p_value']].round(4))\n"
        "grid[grid['feature'] == 'INST_DPD_MAX_12M'][['bin', 'share', 'bad_rate', 'woe', 'points']].round(3)"
    ),
    md("## Phase 6 : challenger LightGBM"),
    code(
        "ch = load('challenger/report.json')\nprint('Hyperparamètres :', ch['best_params'])\n"
        "pd.DataFrame(ch['gini_ci_validation']).T.round(4)"
    ),
    md("## Phase 7 : évaluation finale sur le bloc test"),
    code(
        "ev = load('evaluation/report.json')\n"
        "rows = {m: {'gini': v['gini'], 'ic_bas': v['gini_ci']['ci_low'], 'ic_haut': v['gini_ci']['ci_high'], "
        "'ks': v['ks'], 'pd/observé': v['pd_to_observed'], 'HL p': v['hosmer_lemeshow']['p_value']} "
        "for m, v in ev['discrimination_calibration'].items()}\npd.DataFrame(rows).T.round(4)"
    ),
    code(
        "for f in ['roc', 'cap', 'reliability', 'grades_champion']:\n"
        "    display(Image(filename=str(R / 'evaluation' / 'figures' / f'{f}.png'), width=620))"
    ),
    md("## Phase 8 : stratégie de décision"),
    code(
        "dec = load('decision/report.json')\n"
        "pd.DataFrame({k: {**v['test'], 'cutoff_pd': v['validation']['cutoff_pd']} "
        "for k, v in dec['scenarios'].items()}).T.round(4)"
    ),
    code(
        "display(Image(filename=str(R / 'decision' / 'figures' / 'profit_curve.png'), width=620))\n"
        "pd.read_csv(R / 'decision' / 'reject_inference_experiment.csv').round(4)"
    ),
    md("## Phase 9 : explicabilité et équité"),
    code(
        "fair = pd.read_csv(R / 'audit' / 'fairness.csv')\n"
        "fair[fair['model'] == 'champion'][['attribute', 'group', 'observed_rate', 'pd_to_observed', "
        "'acceptance_rate', 'disparate_impact']].round(4)"
    ),
    code("pd.read_csv(R / 'audit' / 'trade_off.csv').round(4)"),
    md("## Phase 11 : monitoring simulé"),
    code(
        "mon = load('monitoring/monitoring_report.json')\n"
        "pd.DataFrame({m: {k: f\"{v['value']} ({v['status']})\" for k, v in r['drift']['indicators'].items()} "
        "| {'recommandation': r['recommendation']} for m, r in mon.items()})"
    ),
]


def main() -> None:
    """Écrit le notebook puis l'exécute (sorties incluses, lisibles sur GitHub)."""
    nb = nbformat.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(OUT.parent)}}
    )
    OUT.write_text(nbformat.writes(nb) + "\n", encoding="utf-8")
    print(f"Notebook écrit : {OUT}")


if __name__ == "__main__":
    main()
