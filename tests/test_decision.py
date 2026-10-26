from __future__ import annotations

import numpy as np
import pytest

from scoring.decision import Economics, accept_top, optimal_cutoff, profit_curve, swap_set
from scoring.reject_inference import run_experiment

ECO = Economics(lgd=0.6, margin=0.05)


@pytest.fixture(scope="module")
def portfolio() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 20000
    pd_hat = np.clip(rng.beta(1.2, 12, n), 1e-4, 0.9)
    y = (rng.random(n) < pd_hat).astype(int)
    amount = rng.uniform(1e5, 1e6, n)
    return pd_hat, y, amount


def test_break_even() -> None:
    assert pytest.approx(0.05 / 0.65) == ECO.break_even_pd


def test_profit_curve_endpoints(portfolio) -> None:
    pd_hat, y, amount = portfolio
    curve = profit_curve(pd_hat, y, amount, ECO)
    assert curve["acceptance_rate"].iloc[0] == 0 and curve["realised_profit"].iloc[0] == 0
    full = ((1 - y) * 0.05 * amount - y * 0.6 * amount).sum()
    assert curve["realised_profit"].iloc[-1] == pytest.approx(full)
    # Les plus sûrs d'abord : le taux de défaut des acceptés croît avec l'acceptation.
    rates = curve["bad_rate_accepted"].iloc[5:].to_numpy()
    assert rates[-1] > rates[0]


def test_expected_profit_peaks_near_break_even(portfolio) -> None:
    pd_hat, y, amount = portfolio
    curve = profit_curve(pd_hat, y, amount, ECO, n_points=1001)
    best = optimal_cutoff(curve, column="expected_profit")
    assert best["cutoff_pd"] == pytest.approx(ECO.break_even_pd, abs=0.01)


def test_constraint_binds_and_costs(portfolio) -> None:
    pd_hat, y, amount = portfolio
    curve = profit_curve(pd_hat, y, amount, ECO)
    free = optimal_cutoff(curve)
    constrained = optimal_cutoff(curve, 0.95)
    assert constrained["acceptance_rate"] >= 0.95
    assert constrained["realised_profit"] <= free["realised_profit"]


def test_swap_set_partition() -> None:
    new = np.array([1, 1, 0, 0, 1], bool)
    old = np.array([1, 0, 1, 0, 1], bool)
    y = np.array([0, 0, 1, 1, 0])
    table = swap_set(new, old, y).set_index("cell")
    assert table["n"].sum() == 5
    assert table.loc["swap-out (ancien seul)", "bad_rate"] == 1.0
    assert table.loc["swap-in (nouveau seul)", "bad_rate"] == 0.0


def test_accept_top() -> None:
    accepted = accept_top(np.array([0.3, 0.1, 0.2, 0.4]), 0.5)
    assert accepted.tolist() == [False, True, True, False]


def test_reject_inference_reveals_selection_bias() -> None:
    rng = np.random.default_rng(0)
    n = 40000
    X = rng.normal(size=(n, 3))
    logit = -2.6 + X @ np.array([0.9, 0.6, 0.3])
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    # La politique historique voit une variable que le nouveau modèle n'a pas (x0 bruité).
    legacy = 1 / (1 + np.exp(-(X[:, 0] + rng.normal(0, 0.5, n))))
    half = n // 2
    table = run_experiment(
        X[:half], y[:half], legacy[:half], X[half:], y[half:], legacy[half:]
    ).set_index("method")
    oracle = table.loc["oracle (toutes les issues)"]
    kgb = table.loc["acceptés seuls"]
    assert oracle["pd_to_observed_rejected_zone"] == pytest.approx(1.0, abs=0.1)
    assert set(table.index) >= {"augmentation (1/P(acceptation))", "parcelling (facteur 1.5)"}
    assert np.isfinite(kgb["gini_rejected_zone"])
