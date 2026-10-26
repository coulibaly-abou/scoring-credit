from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scoring.evaluation import (
    RatingScale,
    build_rating_scale,
    cap_points,
    grade_table,
    hosmer_lemeshow,
    reliability_table,
    roc_points,
    segment_performance,
    weighted_performance,
)
from scoring.plots import curve_plot, grades_plot, reliability_plot


@pytest.fixture(scope="module")
def calibrated() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    score = rng.normal(560, 40, 40000)
    pd_true = 1 / (1 + np.exp(-(-2.5 - (score - 560) / 28.85)))
    y = (rng.random(40000) < pd_true).astype(int)
    return score, pd_true, y


def test_curves_and_cap_ratio(calibrated) -> None:
    _, pd_hat, y = calibrated
    roc = roc_points(y, pd_hat)
    assert roc["fpr"].iloc[0] == 0 and roc["tpr"].iloc[-1] == 1
    cap = cap_points(y, pd_hat)
    assert cap["defaults_captured"].is_monotonic_increasing
    assert cap["defaults_captured"].iloc[-1] == pytest.approx(1.0)


def test_well_calibrated_model_passes_hl(calibrated) -> None:
    _, pd_hat, y = calibrated
    assert hosmer_lemeshow(y, pd_hat)["p_value"] > 0.01
    assert hosmer_lemeshow(y, np.clip(pd_hat * 1.5, 0, 1))["p_value"] < 0.001
    table = reliability_table(y, pd_hat)
    assert len(table) == 10 and table["n"].sum() == len(y)


def test_rating_scale_is_monotone_and_ordered(calibrated) -> None:
    score, pd_hat, y = calibrated
    scale = build_rating_scale(score, y, max_grades=8, min_share=0.05)
    grades = scale.assign(score)
    assert grades.min() == 1 and grades.max() == scale.n_grades
    assert score[grades == 1].min() > score[grades == scale.n_grades].max()
    grade_pd = {g: float(pd_hat[grades == g].mean()) for g in range(1, scale.n_grades + 1)}
    table = grade_table(grades, y, pd_hat, grade_pd, alpha=0.01)
    assert table["monotone"].all()
    assert table["rejected"].sum() <= 1
    assert (table["share"] >= 0.05 - 1e-3).all()


def test_binomial_test_flags_underestimated_grade() -> None:
    grades = np.r_[np.ones(5000, dtype=int), np.full(5000, 2)]
    rng = np.random.default_rng(0)
    y = np.r_[rng.random(5000) < 0.02, rng.random(5000) < 0.15].astype(int)
    table = grade_table(grades, y, np.zeros(10000), {1: 0.02, 2: 0.08}, alpha=0.01)
    assert table["rejected"].tolist() == [False, True]


def test_rating_scale_assign_edges() -> None:
    scale = RatingScale(np.array([500.0, 600.0]))
    assert scale.assign(np.array([450, 500, 550, 650])).tolist() == [3, 2, 2, 1]


def test_segments_and_weighted(calibrated) -> None:
    _, pd_hat, y = calibrated
    seg = segment_performance(
        y, pd_hat, {"tous": np.ones(len(y), bool), "minuscule": np.arange(len(y)) < 10}
    )
    assert np.isnan(seg.loc[1, "gini"])  # trop peu de défauts : Gini non calculé
    w = weighted_performance(y, pd_hat, np.ones(len(y)))
    assert w["ess"] == pytest.approx(len(y))
    assert w["weighted_mean_pd"] == pytest.approx(pd_hat.mean())


def test_figures_are_written(tmp_path: Path, calibrated) -> None:
    _, pd_hat, y = calibrated
    curves = {n: roc_points(y, pd_hat) for n in ("champion", "challenger", "legacy")}
    curve_plot(
        curves,
        "fpr",
        "tpr",
        "ROC",
        "x",
        "y",
        dict.fromkeys(curves, 0.7),
        "AUC",
        tmp_path / "roc.png",
    )
    reliability_plot({"champion": reliability_table(y, pd_hat)}, tmp_path / "rel.png")
    grades_plot(
        pd.DataFrame({"grade": [1, 2], "observed_rate": [0.02, 0.1], "grade_pd": [0.025, 0.09]}),
        tmp_path / "g.png",
    )
    assert all((tmp_path / f).stat().st_size > 5000 for f in ("roc.png", "rel.png", "g.png"))
