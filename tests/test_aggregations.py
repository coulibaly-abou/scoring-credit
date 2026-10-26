"""Agrégats vérifiés contre des valeurs calculées à la main sur des mini-tables."""

from __future__ import annotations

import polars as pl
import pytest

from scoring.features.aggregations import (
    application_features,
    bureau_balance_by_credit,
    bureau_features,
    credit_card_features,
    installments_by_instalment,
    installments_features,
    pos_cash_features,
    previous_features,
    ratio,
)


def _row(block, client: int = 1) -> dict:
    df = block.frame.collect()
    return df.filter(pl.col("SK_ID_CURR") == client).row(0, named=True)


def test_ratio_protects_zero_and_negative_denominators() -> None:
    df = pl.DataFrame({"n": [1.0, 1.0, 1.0, 1.0], "d": [2.0, 0.0, -1.0, None]})
    assert df.select(ratio(pl.col("n"), pl.col("d")))["n"].to_list() == [0.5, None, None, None]


@pytest.fixture
def bureau() -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 1, 1],
            "SK_ID_BUREAU": [10, 11, 12],
            "CREDIT_ACTIVE": ["Active", "Closed", "Active"],
            "CREDIT_CURRENCY": ["currency 1", "currency 1", "currency 2"],
            "CREDIT_TYPE": ["Credit card", "Consumer credit", "Consumer credit"],
            "DAYS_CREDIT": [-100, -800, -200],
            "DAYS_CREDIT_ENDDATE": [300.0, -400.0, 50.0],
            "AMT_CREDIT_SUM": [1000.0, 500.0, 9999.0],
            "AMT_CREDIT_SUM_DEBT": [400.0, 0.0, 9999.0],
            "AMT_CREDIT_SUM_OVERDUE": [10.0, 0.0, 9999.0],
            "CREDIT_DAY_OVERDUE": [5, 0, 0],
            "CNT_CREDIT_PROLONG": [1, 0, 0],
        }
    )


@pytest.fixture
def bureau_balance() -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "SK_ID_BUREAU": [10, 10, 10, 10, 99],  # 99 : orphelin, ignoré
            "MONTHS_BALANCE": [-1, -2, -20, -30, -1],
            "STATUS": ["0", "2", "C", "X", "5"],
        }
    )


def test_bureau_balance_by_credit(bureau_balance: pl.LazyFrame) -> None:
    row = bureau_balance_by_credit(bureau_balance).filter(pl.col("SK_ID_BUREAU") == 10).collect()
    assert row.row(0, named=True) == {
        "SK_ID_BUREAU": 10,
        "bb_n_months": 4,
        "bb_dpd_share": 0.25,
        "bb_dpd_share_12m": 0.5,
        "bb_worst_status": 2,
    }


def test_bureau_features(bureau: pl.LazyFrame, bureau_balance: pl.LazyFrame) -> None:
    row = _row(bureau_features(bureau, bureau_balance))
    assert row["BUR_N_CREDITS"] == 3
    assert row["BUR_N_ACTIVE"] == 2
    assert row["BUR_N_CREDITS_12M"] == 2
    assert row["BUR_DAYS_LAST_CREDIT"] == -100
    # Montants : devise principale uniquement, crédit 12 (currency 2) exclu.
    assert row["BUR_DEBT_ACTIVE"] == 400.0
    assert row["BUR_DEBT_RATIO_ACTIVE"] == pytest.approx(0.4)
    assert row["BUR_OVERDUE_AMT"] == 10.0
    assert row["BUR_N_CREDIT_CARDS"] == 1
    assert row["BUR_REMAINING_DAYS_MAX"] == 300.0
    assert row["BUR_BB_WORST_STATUS"] == 2


def test_previous_features() -> None:
    previous = pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1],
            "SK_ID_PREV": [1, 2, 3, 4],
            "NAME_CONTRACT_STATUS": ["Approved", "Refused", "Approved", "Canceled"],
            "DAYS_DECISION": [-100, -200, -900, -50],
            "AMT_APPLICATION": [1000.0, 500.0, 300.0, 100.0],
            "AMT_CREDIT": [800.0, 0.0, 300.0, 0.0],
            "CNT_PAYMENT": [12.0, None, 24.0, None],
            "RATE_DOWN_PAYMENT": [0.1, None, 0.0, None],
            "DAYS_LAST_DUE_1ST_VERSION": [150.0, None, -400.0, None],
        }
    )
    row = _row(previous_features(previous))
    assert (row["PREV_N"], row["PREV_N_APPROVED"], row["PREV_N_REFUSED"]) == (4, 2, 1)
    assert row["PREV_REFUSED_SHARE"] == 0.25
    assert (row["PREV_N_12M"], row["PREV_N_REFUSED_12M"]) == (3, 1)
    assert row["PREV_ASKED_GRANTED_RATIO"] == pytest.approx((1000 / 800 + 1) / 2)
    assert row["PREV_N_RUNNING"] == 1


@pytest.fixture
def installments() -> pl.LazyFrame:
    # Échéance 1 payée en deux fois (dont la dernière avec 5 jours de retard),
    # échéance 2 payée à l'heure mais à 50 %, échéance 3 ancienne et en retard.
    return pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1],
            "SK_ID_PREV": [7, 7, 7, 7],
            "NUM_INSTALMENT_VERSION": [1.0, 1.0, 1.0, 1.0],
            "NUM_INSTALMENT_NUMBER": [1, 1, 2, 3],
            "DAYS_INSTALMENT": [-60.0, -60.0, -30.0, -500.0],
            "DAYS_ENTRY_PAYMENT": [-62.0, -55.0, -31.0, -460.0],
            "AMT_INSTALMENT": [100.0, 100.0, 100.0, 100.0],
            "AMT_PAYMENT": [60.0, 40.0, 50.0, 100.0],
        }
    )


def test_partial_payments_are_merged(installments: pl.LazyFrame) -> None:
    df = installments_by_instalment(installments).sort("NUM_INSTALMENT_NUMBER").collect()
    assert df["AMT_PAYMENT"].to_list() == [100.0, 50.0, 100.0]
    assert df["dpd"].to_list() == [5.0, 0.0, 40.0]


def test_installments_features(installments: pl.LazyFrame) -> None:
    row = _row(installments_features(installments))
    assert row["INST_N"] == 3
    assert row["INST_LATE_SHARE"] == pytest.approx(2 / 3)
    assert row["INST_LATE_SHARE_12M"] == pytest.approx(1 / 2)
    assert row["INST_LATE_TREND"] == pytest.approx(1 / 2 - 2 / 3)
    assert row["INST_LATE30_SHARE"] == pytest.approx(1 / 3)
    assert (row["INST_DPD_MAX"], row["INST_DPD_MAX_12M"]) == (40.0, 5.0)
    assert row["INST_UNDERPAID_SHARE"] == pytest.approx(1 / 3)


def test_pos_cash_features() -> None:
    pos = pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1],
            "SK_ID_PREV": [7, 7, 8, 8],
            "MONTHS_BALANCE": [-2, -1, -5, -4],
            "SK_DPD_DEF": [0, 3, 0, 0],
            "NAME_CONTRACT_STATUS": ["Active", "Active", "Active", "Completed"],
            "CNT_INSTALMENT_FUTURE": [6.0, 5.0, 1.0, 0.0],
        }
    )
    row = _row(pos_cash_features(pos))
    assert (row["POS_N_MONTHS"], row["POS_N_LOANS"]) == (4, 2)
    assert row["POS_DPD_SHARE"] == 0.25
    assert row["POS_N_ACTIVE"] == 1  # le crédit 8 est soldé au dernier mois
    assert row["POS_REMAINING_INSTALMENTS"] == 5.0


def test_credit_card_features() -> None:
    cc = pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 1, 1],
            "SK_ID_PREV": [9, 9, 9],
            "MONTHS_BALANCE": [-1, -2, -20],
            "AMT_BALANCE": [900.0, 500.0, 100.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [1000.0, 1000.0, 0.0],  # plafond nul : ratio manquant
            "SK_DPD_DEF": [0, 0, 2],
            "AMT_DRAWINGS_ATM_CURRENT": [0.0, 300.0, None],
            "AMT_PAYMENT_TOTAL_CURRENT": [50.0, 100.0, 10.0],
            "AMT_INST_MIN_REGULARITY": [50.0, 50.0, 10.0],
        }
    )
    row = _row(credit_card_features(cc))
    assert row["CC_UTIL_MEAN"] == pytest.approx(0.7)
    assert row["CC_UTIL_MAX"] == pytest.approx(0.9)
    assert row["CC_UTIL_TREND"] == pytest.approx(0.0)
    assert row["CC_DPD_SHARE"] == pytest.approx(1 / 3)
    assert row["CC_PAYMENT_MIN_RATIO"] == pytest.approx((1 + 2 + 1) / 3)


def test_application_features() -> None:
    app = pl.LazyFrame(
        {
            "AMT_CREDIT": [200.0],
            "AMT_INCOME_TOTAL": [100.0],
            "AMT_ANNUITY": [20.0],
            "AMT_GOODS_PRICE": [180.0],
            "DAYS_BIRTH": [-3652.5],
            "DAYS_EMPLOYED": [-365.25],
            "CNT_FAM_MEMBERS": [2.0],
        }
    )
    row = application_features(app).collect().row(0, named=True)
    assert row["APP_CREDIT_INCOME"] == 2.0
    assert row["APP_ANNUITY_INCOME"] == 0.2
    assert row["APP_GOODS_CREDIT"] == 0.9
    assert row["APP_AGE_YEARS"] == pytest.approx(10.0)
    assert row["APP_EMPLOYED_AGE"] == pytest.approx(0.1)
    assert row["APP_INCOME_PER_PERSON"] == 50.0
