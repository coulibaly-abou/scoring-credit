"""Service, API et monitoring sur un bundle synthétique aux 18 variables réelles du champion."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import get_args

import joblib
import numpy as np
import polars as pl
import pytest

from scoring.config import BinningParams, ScalingConfig, load_config
from scoring.features.binning import VariableSpec, fit_variable, to_array
from scoring.models.scorecard import ScorecardModel
from scoring.monitoring import (
    AMBER,
    GREEN,
    RED,
    backtest_report,
    drift_report,
    load_thresholds,
    recommendation,
    status_band,
    status_upper,
)
from scoring.serving.schemas import Application, Education, IncomeType, Occupation
from scoring.serving.service import (
    DECISION_ACCEPT,
    DECISION_REFUSE,
    DECISION_REVIEW,
    ScoringService,
)

NUMERIC = {
    "EXT_SOURCE_3": (0, 1, "descending"),
    "EXT_SOURCE_2": (0, 1, "descending"),
    "EXT_SOURCE_1": (0, 1, "descending"),
    "INST_DPD_MAX_12M": (0, 30, "ascending"),
    "APP_GOODS_CREDIT": (0.6, 1.0, "descending"),
    "CC_UTIL_MEAN_12M": (0, 1.2, "ascending"),
    "DAYS_EMPLOYED": (-8000, 0, "ascending"),
    "PREV_REFUSED_SHARE": (0, 1, "ascending"),
    "BUR_DEBT_RATIO_ACTIVE": (0, 1, "ascending"),
    "INST_LATE_SHARE": (0, 1, "ascending"),
    "APP_ANNUITY_CREDIT": (0.03, 0.1, "descending"),
    "BUR_ACTIVE_SHARE": (0, 1, "ascending"),
    "PREV_ASKED_GRANTED_RATIO": (0.8, 1.2, "descending"),
    "PREV_AMT_CREDIT_MEAN": (1e4, 1e6, "descending"),
    "OWN_CAR_AGE": (0, 30, "ascending"),
}
CATEGORICAL = {
    "OCCUPATION_TYPE": get_args(Occupation),
    "NAME_INCOME_TYPE": get_args(IncomeType),
    "NAME_EDUCATION_TYPE": get_args(Education),
}
FEATURES = [*NUMERIC, *CATEGORICAL]


def _population(n: int, seed: int, shift: float = 0.0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    cols: dict[str, object] = {}
    risk = np.zeros(n)
    for f, (low, high, trend) in NUMERIC.items():
        x = rng.uniform(low, high, n) + shift * (high - low)
        cols[f] = x
        z = (x - low) / (high - low)
        risk += 0.4 * (z if trend == "ascending" else -z)
    for f, values in CATEGORICAL.items():
        cols[f] = rng.choice(list(values), n)
    cols["EXT_SOURCE_1"] = np.where(rng.random(n) < 0.5, np.nan, cols["EXT_SOURCE_1"])  # type: ignore[call-overload]
    y = (rng.random(n) < 1 / (1 + np.exp(-(risk - 2.0)))).astype(int)
    df = pl.DataFrame(cols).with_columns(pl.col(pl.Float64).fill_nan(None))
    return df.with_columns(TARGET=pl.Series(y), SK_ID_CURR=pl.Series(np.arange(n)))


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    train = _population(20000, 0)
    y = train["TARGET"].to_numpy()
    params = BinningParams(
        min_bin_size=0.05,
        max_n_bins=5,
        max_n_prebins=20,
        cat_cutoff=0.01,
        default_trend="auto_asc_desc",
    )
    binnings = {}
    for f in FEATURES:
        spec = (
            VariableSpec(f, "categorical", "none")
            if f in CATEGORICAL
            else VariableSpec(f, "numerical", NUMERIC[f][2])
        )
        binnings[f] = fit_variable(spec, to_array(train[f]), y, params)
    model = ScorecardModel(
        FEATURES, binnings, {}, ScalingConfig(base_score=600, base_odds=50, pdo=20)
    )
    model.fit(train, y).calibrate(train, y, "platt")
    pd_hat = model.predict_pd(train)
    out = tmp_path_factory.mktemp("bundle")
    joblib.dump(model, out / "model.joblib")
    metadata = {
        "model_name": "test",
        "model_version": "test-1",
        "created_at": "2026-10-26T00:00:00+00:00",
        "git_commit": "abc",
        "features": FEATURES,
        "input_schema": {f: "categorical" if f in CATEGORICAL else "numerical" for f in FEATURES},
        "cutoff_pd": float(np.quantile(pd_hat, 0.8)),
        "manual_review_relative_band": 0.25,
        "grade_edges": np.quantile(model.score(train), [0.25, 0.5, 0.75]).tolist(),
        "grade_pd": {"1": 0.03, "2": 0.06, "3": 0.1, "4": 0.2},
        "reason_codes": {
            f: {"code": f"R{i:02d}", "label": f"Motif {f}"} for i, f in enumerate(FEATURES)
        },
        "test_gini": 0.5,
        "external_score_features": ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"],
    }
    (out / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return out


@pytest.fixture(scope="module")
def service(bundle: Path) -> ScoringService:
    return ScoringService.load(bundle)


def _app(row: dict) -> dict:
    return {
        k: (None if (isinstance(v, float) and np.isnan(v)) else v)
        for k, v in row.items()
        if k in FEATURES
    }


def test_schema_matches_real_champion_features() -> None:
    # Garde-fou : le schéma de l'API doit couvrir exactement les variables du champion.
    selected = json.loads(Path("reports/selection/summary.json").read_text("utf-8"))["selected"]
    assert set(Application.model_fields) - {"application_id"} == set(selected) == set(FEATURES)


def test_reason_catalogue_covers_champion() -> None:
    cfg = load_config()
    from scoring.explain import load_reason_codes

    selected = json.loads((cfg.paths.reports / "selection" / "summary.json").read_text("utf-8"))[
        "selected"
    ]
    assert set(selected) <= set(load_reason_codes(cfg.root / "configs" / "reason_codes.yaml"))


def test_service_decisions_and_reasons(service: ScoringService) -> None:
    apps = [_app(r) for r in _population(300, 1).iter_rows(named=True)]
    results = service.score(apps)
    decisions = {r["decision"] for r in results}
    assert decisions <= {DECISION_ACCEPT, DECISION_REVIEW, DECISION_REFUSE}
    for r in results:
        assert 0 < r["pd"] < 1 and 1 <= r["grade"] <= 4
        if r["decision"] == DECISION_ACCEPT:
            assert r["reason_codes"] == []
        else:
            assert 1 <= len(r["reason_codes"]) <= 3
            lost = [x["points_lost"] for x in r["reason_codes"]]
            assert lost == sorted(lost, reverse=True)
            actionable = [x["feature"] for x in r["reason_codes_actionable"]]
            assert actionable and not any(f.startswith("EXT_SOURCE") for f in actionable)


def test_decision_bands(service: ScoringService) -> None:
    c = service.metadata["cutoff_pd"]
    assert service.decide(np.array([c * 0.9, c * 1.1, c * 1.5])) == [
        DECISION_ACCEPT,
        DECISION_REVIEW,
        DECISION_REFUSE,
    ]


def test_missing_history_is_scored(service: ScoringService) -> None:
    minimal = {
        "APP_GOODS_CREDIT": 0.9,
        "APP_ANNUITY_CREDIT": 0.05,
        "NAME_INCOME_TYPE": "Working",
        "NAME_EDUCATION_TYPE": "Higher education",
    }
    [result] = service.score([minimal])
    assert np.isfinite(result["pd"])


@pytest.fixture
def client(bundle: Path):
    """Client neuf à chaque test : l'app est globale, son état (limiteur) ne doit pas fuir."""
    from fastapi.testclient import TestClient

    import scoring.serving.api as api

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(api.BUNDLE_ENV, str(bundle))
        mp.setenv(api.API_KEY_ENV, TEST_API_KEY)
        with TestClient(api.app, headers={"X-API-Key": TEST_API_KEY}) as c:
            yield c


TEST_API_KEY = "cle-de-test-suffisamment-longue"


def test_api_requires_valid_key(client) -> None:
    payload = _app(next(_population(1, 2).iter_rows(named=True)))
    assert client.get("/health", headers={"X-API-Key": ""}).status_code == 200  # sonde ouverte
    for headers in ({"X-API-Key": ""}, {"X-API-Key": "mauvaise-cle-de-meme-longueur!!"}):
        assert client.get("/model", headers=headers).status_code == 401
        assert client.post("/score", json=payload, headers=headers).status_code == 401
    detail = client.get("/model", headers={"X-API-Key": "x"}).json()["detail"]
    assert TEST_API_KEY not in detail


def test_api_refuses_to_start_without_strong_key(bundle: Path) -> None:
    from fastapi.testclient import TestClient

    import scoring.serving.api as api

    for weak in ("", "courte"):
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv(api.BUNDLE_ENV, str(bundle))
            mp.setenv(api.API_KEY_ENV, weak)
            with pytest.raises(RuntimeError, match=api.API_KEY_ENV), TestClient(api.app):
                pass


def test_rate_limiter_blocks_then_recovers() -> None:
    from scoring.serving.api import RateLimiter

    now = [1000.0]
    limiter = RateLimiter(max_requests=2, window_s=60.0, clock=lambda: now[0])
    assert limiter.allow("a") and limiter.allow("a")
    assert not limiter.allow("a")
    assert limiter.allow("b")  # chaque client a son propre compteur
    now[0] += 61.0
    assert limiter.allow("a")


def test_api_rate_limit_returns_429(bundle: Path) -> None:
    from fastapi.testclient import TestClient

    import scoring.serving.api as api

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(api.BUNDLE_ENV, str(bundle))
        mp.setenv(api.API_KEY_ENV, TEST_API_KEY)
        mp.setenv(api.RATE_LIMIT_ENV, "3")
        with TestClient(api.app, headers={"X-API-Key": TEST_API_KEY}) as c:
            codes = [c.get("/model").status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_api_endpoints(client) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model").json()
    assert info["model_version"] == "test-1" and info["n_grades"] == 4
    payload = _app(next(_population(1, 2).iter_rows(named=True)))
    response = client.post("/score", json={**payload, "application_id": "A1"})
    assert response.status_code == 200
    body = response.json()
    assert body["application_id"] == "A1" and "X-Process-Time-Ms" in response.headers


def test_api_rejects_invalid_input(client) -> None:
    base = _app(next(_population(1, 3).iter_rows(named=True)))
    for bad in (
        {"EXT_SOURCE_2": 1.5},
        {"NAME_INCOME_TYPE": "Astronaut"},
        {"DAYS_EMPLOYED": 10},
        {"UNKNOWN": 1},
    ):
        assert client.post("/score", json={**base, **bad}).status_code == 422
    missing = {k: v for k, v in base.items() if k != "APP_ANNUITY_CREDIT"}
    assert client.post("/score", json=missing).status_code == 422


def test_api_batch_and_latency(client) -> None:
    apps = [_app(r) for r in _population(50, 4).iter_rows(named=True)]
    response = client.post("/score/batch", json={"applications": apps})
    assert response.status_code == 200 and len(response.json()) == 50
    durations = []
    for app in apps[:30]:
        start = time.perf_counter()
        client.post("/score", json=app)
        durations.append(time.perf_counter() - start)
    assert np.percentile(durations, 95) < 0.2  # p95 < 200 ms (critère de succès du cadrage)


def test_monitoring_statuses() -> None:
    assert status_upper(0.05, {"amber": 0.1, "red": 0.25}) == GREEN
    assert status_upper(0.3, {"amber": 0.1, "red": 0.25}) == RED
    assert status_band(1.0, {"amber": [0.85, 1.15], "red": [0.75, 1.25]}) == GREEN
    assert status_band(0.8, {"amber": [0.85, 1.15], "red": [0.75, 1.25]}) == AMBER


def test_drift_and_backtest(service: ScoringService) -> None:
    thresholds = load_thresholds(Path("configs/monitoring.yaml"))
    reference_cohort = _population(5000, 9)
    thresholds["reference_gini"] = backtest_report(service, reference_cohort, thresholds)[
        "indicators"
    ]["gini"]["value"]
    reference = _population(5000, 10)
    stable = drift_report(service, reference, _population(5000, 11), thresholds)
    shifted = drift_report(service, reference, _population(5000, 12, shift=0.3), thresholds)
    assert stable["indicators"]["score_psi"]["status"] == GREEN
    assert shifted["indicators"]["score_psi"]["status"] in (AMBER, RED)
    assert shifted["indicators"]["variables_psi_red"]["value"] >= 3
    assert "refonte" in recommendation(shifted, None)
    backtest = backtest_report(service, _population(5000, 13), thresholds)
    assert backtest["indicators"]["gini"]["status"] == GREEN
