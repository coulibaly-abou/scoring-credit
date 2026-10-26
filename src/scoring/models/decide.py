"""Orchestration de la Phase 8 : cut-off, sensibilités, swap-set, reject inference.

Les cut-offs (seuils de PD) sont **choisis sur la validation** puis **appliqués au
test** : le profit rapporté est un profit hors échantillon, pas celui du point
optimisé.
"""

from __future__ import annotations

import itertools
import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from scoring.config import Config
from scoring.decision import Economics, accept_top, optimal_cutoff, profit_curve, swap_set
from scoring.models.evaluate import load_models, predict
from scoring.models.train_scorecard import load_block
from scoring.plots import INK_SECONDARY, MODEL_STYLE, MUTED, SURFACE, new_axes, save_figure
from scoring.reject_inference import run_experiment

logger = logging.getLogger(__name__)

CURVE_MODELS = ("champion", "challenger", "legacy")


def _apply_threshold(
    pd_hat: np.ndarray, y: np.ndarray, amount: np.ndarray, eco: Economics, threshold: float
) -> dict[str, float]:
    accepted = pd_hat <= threshold
    ead = eco.ead_factor * amount[accepted]
    d = y[accepted]
    return {
        "acceptance_rate": float(accepted.mean()),
        "bad_rate_accepted": float(d.mean()) if accepted.any() else float("nan"),
        "realised_profit": float(((1 - d) * eco.margin * ead - d * eco.lgd * ead).sum()),
        "profit_per_application": float(
            ((1 - d) * eco.margin * ead - d * eco.lgd * ead).sum() / len(y)
        ),
    }


def _profit_plot(curves: dict[str, pd.DataFrame], marks: dict[str, float], path: Any) -> None:
    fig, ax = new_axes(
        "Profit réalisé selon le taux d'acceptation (validation)",
        "Taux d'acceptation",
        "Profit (milliards d'unités monétaires)",
    )
    for name, curve in curves.items():
        s = MODEL_STYLE[name]
        ax.plot(
            curve["acceptance_rate"],
            curve["realised_profit"] / 1e9,
            color=s["color"],
            linestyle=s["linestyle"],
            linewidth=2,
            label=s["label"],
        )
    for rate in marks.values():
        ax.axvline(rate, color=MUTED, linewidth=0.8, linestyle=(0, (2, 2)))
    for label, rate in marks.items():
        ax.text(
            rate,
            ax.get_ylim()[0],
            f" {label}",
            color=INK_SECONDARY,
            fontsize=7,
            rotation=90,
            va="bottom",
        )
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    legend = ax.legend(loc="upper left", frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    save_figure(fig, path)


def _bad_rate_plot(curves: dict[str, pd.DataFrame], path: Any) -> None:
    fig, ax = new_axes(
        "Taux de défaut des acceptés selon le taux d'acceptation (validation)",
        "Taux d'acceptation",
        "Taux de défaut des acceptés",
    )
    for name, curve in curves.items():
        s = MODEL_STYLE[name]
        c = curve[curve["acceptance_rate"] >= 0.05]
        ax.plot(
            c["acceptance_rate"],
            c["bad_rate_accepted"],
            color=s["color"],
            linestyle=s["linestyle"],
            linewidth=2,
            label=s["label"],
        )
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_facecolor(SURFACE)
    legend = ax.legend(loc="upper left", frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    save_figure(fig, path)


def run_decision(cfg: Config) -> dict[str, Any]:
    """Stratégie de décision ; écrit ``reports/decision``."""
    econ = cfg.economics
    eco = Economics(econ.lgd, econ.net_margin, econ.ead_factor)
    train, valid, test = (load_block(cfg, s) for s in ("train", "validation", "test"))
    y_va, y_te = valid["TARGET"].to_numpy(), test["TARGET"].to_numpy()
    amt_va, amt_te = valid["AMT_CREDIT"].to_numpy(), test["AMT_CREDIT"].to_numpy()
    models = load_models(cfg)
    pd_va = {n: predict(n, models[n], valid, cfg) for n in CURVE_MODELS}
    pd_te = {n: predict(n, models[n], test, cfg) for n in CURVE_MODELS}
    score_va = models["champion"].score(valid)

    out = cfg.paths.reports / "decision"
    out.mkdir(parents=True, exist_ok=True)
    curves = {
        n: profit_curve(pd_va[n], y_va, amt_va, eco, score_va if n == "champion" else None)
        for n in CURVE_MODELS
    }
    for n, c in curves.items():
        c.to_csv(out / f"profit_curve_{n}.csv", index=False)

    constraints = {"sans contrainte": 0.0, "principal (>= 80 %)": econ.acceptance.main}
    constraints.update({f"sensibilité (>= {r:.0%})": r for r in econ.acceptance.sensitivity})
    scenarios = {}
    for model in CURVE_MODELS:
        unconstrained = optimal_cutoff(curves[model], 0.0)
        for label, min_rate in constraints.items():
            point = optimal_cutoff(curves[model], min_rate)
            on_test = _apply_threshold(pd_te[model], y_te, amt_te, eco, float(point["cutoff_pd"]))
            scenarios[f"{model} | {label}"] = {
                "validation": {
                    "acceptance_rate": float(point["acceptance_rate"]),
                    "cutoff_pd": float(point["cutoff_pd"]),
                    "cutoff_score": (
                        None if np.isnan(point["cutoff_score"]) else float(point["cutoff_score"])
                    ),
                    "bad_rate_accepted": float(point["bad_rate_accepted"]),
                    "realised_profit": float(point["realised_profit"]),
                    "cost_of_constraint": float(
                        unconstrained["realised_profit"] - point["realised_profit"]
                    ),
                },
                "test": on_test,
            }

    # Sensibilités (champion, validation).
    sens = econ.sensitivity
    grid = []
    for lgd, margin, ead in itertools.product(sens.lgd, sens.net_margin, sens.ead_factor):
        e = Economics(lgd, margin, ead)
        c = profit_curve(pd_va["champion"], y_va, amt_va, e)
        best = optimal_cutoff(c)
        at_main = optimal_cutoff(c, econ.acceptance.main)
        grid.append(
            {
                "lgd": lgd,
                "net_margin": margin,
                "ead_factor": ead,
                "break_even_pd": e.break_even_pd,
                "optimal_acceptance": float(best["acceptance_rate"]),
                "optimal_profit": float(best["realised_profit"]),
                "profit_at_main_constraint": float(at_main["realised_profit"]),
                "cost_of_constraint": float(best["realised_profit"] - at_main["realised_profit"]),
            }
        )
    pd.DataFrame(grid).to_csv(out / "sensitivity.csv", index=False)

    # Swap-set au taux principal (test).
    rate = econ.acceptance.main
    swaps = {
        "champion_vs_legacy": swap_set(
            accept_top(pd_te["champion"], rate), accept_top(pd_te["legacy"], rate), y_te
        ),
        "challenger_vs_champion": swap_set(
            accept_top(pd_te["challenger"], rate), accept_top(pd_te["champion"], rate), y_te
        ),
    }
    for name, table in swaps.items():
        table.to_csv(out / f"swap_set_{name}.csv", index=False)

    # Reject inference simulée (WOE du champion, politique historique = legacy).
    champion = models["champion"]
    experiment = run_experiment(
        champion.woe_matrix(train),
        train["TARGET"].to_numpy(),
        predict("legacy", models["legacy"], train, cfg),
        champion.woe_matrix(test),
        y_te,
        pd_te["legacy"],
        reject_rate=1 - econ.acceptance.main,
    )
    experiment.to_csv(out / "reject_inference_experiment.csv", index=False)

    figures = out / "figures"
    marks = {"70 %": 0.7, "80 %": 0.8, "90 %": 0.9}
    _profit_plot(curves, marks, figures / "profit_curve.png")
    _bad_rate_plot(curves, figures / "bad_rate_curve.png")

    report = {
        "economics": {
            "lgd": eco.lgd,
            "net_margin": eco.margin,
            "ead_factor": eco.ead_factor,
            "break_even_pd": eco.break_even_pd,
        },
        "scenarios": scenarios,
        "swap_sets": {k: v.to_dict(orient="records") for k, v in swaps.items()},
        "reject_inference": experiment.to_dict(orient="records"),
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    logger.info("Stratégie de décision écrite dans %s", out)
    return report
