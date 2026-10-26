"""Figures statiques du dossier de modélisation (PNG, thème clair).

Palette catégorielle validée (ordre fixe, ne jamais réordonner) : chaque modèle garde
sa couleur dans toutes les figures. L'identité n'est jamais portée par la couleur
seule : étiquettes directes et styles de trait distincts, et chaque figure a sa
table CSV dans ``reports/evaluation``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # rendu sans affichage (CI, serveur)
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
MODEL_STYLE = {
    "champion": {"color": "#2a78d6", "linestyle": "-", "label": "Champion (scorecard)"},
    "challenger": {"color": "#eb6834", "linestyle": "--", "label": "Challenger (LightGBM)"},
    "legacy": {"color": "#1baf7a", "linestyle": ":", "label": "Legacy simulé"},
}


def new_axes(title: str, xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    """Figure au format du dossier : surface claire, grille et axes discrets."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    return fig, ax


def save_figure(fig: Figure, path: Path) -> None:
    """Enregistre la figure en PNG (répertoires créés si besoin)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def curve_plot(
    curves: dict[str, pd.DataFrame],
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    metric: dict[str, float],
    metric_name: str,
    path: Path,
) -> None:
    """ROC ou CAP : une courbe par modèle, diagonale de référence, étiquette directe."""
    fig, ax = new_axes(title, xlabel, ylabel)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    ax.text(0.62, 0.55, "aléatoire", color=MUTED, fontsize=8, rotation=33)
    for name, df in curves.items():
        style = MODEL_STYLE[name]
        ax.plot(
            df[x],
            df[y],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2,
            label=f"{style['label']} — {metric_name} {metric[name]:.3f}",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    save_figure(fig, path)


def reliability_plot(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """PD moyenne prédite vs taux observé par décile, diagonale = calibration parfaite."""
    fig, ax = new_axes(
        "Calibration par décile de PD (bloc test)", "PD moyenne prédite", "Taux de défaut observé"
    )
    top = (
        max(float(t[["mean_pd", "observed_rate"]].to_numpy().max()) for t in tables.values()) * 1.08
    )
    ax.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    markers = {"champion": "o", "challenger": "s", "legacy": "^"}
    for name, t in tables.items():
        style = MODEL_STYLE[name]
        ax.plot(
            t["mean_pd"],
            t["observed_rate"],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2,
            marker=markers[name],
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=style["label"],
        )
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    legend = ax.legend(loc="upper left", frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    save_figure(fig, path)


def grades_plot(grades: pd.DataFrame, path: Path) -> None:
    """Taux de défaut observé par classe (barres) et PD de classe (repère)."""
    fig, ax = new_axes(
        "Classes de risque du champion (bloc test)",
        "Classe (1 = meilleur risque)",
        "Taux de défaut",
    )
    color = MODEL_STYLE["champion"]["color"]
    ax.bar(
        grades["grade"],
        grades["observed_rate"],
        width=0.72,
        color=color,
        edgecolor=SURFACE,
        linewidth=2,
        label="Taux observé",
    )
    ax.scatter(
        grades["grade"],
        grades["grade_pd"],
        marker="_",
        s=420,
        color=INK,
        linewidths=2,
        label="PD de la classe",
        zorder=3,
    )
    offset = 0.012 * float(grades[["observed_rate", "grade_pd"]].to_numpy().max())
    for _, row in grades.iterrows():
        # Au-dessus de la barre ET du repère de PD : jamais sur le trait.
        ax.text(
            row["grade"],
            max(row["observed_rate"], row["grade_pd"]) + offset,
            f"{row['observed_rate']:.1%}",
            ha="center",
            va="bottom",
            fontsize=7,
            color=INK_SECONDARY,
        )
    ax.set_xticks(grades["grade"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    legend = ax.legend(loc="upper left", frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    save_figure(fig, path)
