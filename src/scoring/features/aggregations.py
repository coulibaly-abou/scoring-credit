"""Agrégation des tables secondaires au niveau client.

Parti pris : un jeu de variables **restreint et interprétable** (environ 70), chacune
avec un sens métier documenté, plutôt que des centaines d'agrégats mécaniques
(min/max/mean/sum de chaque colonne). La scorecard (Phase 5) exige des variables
qu'un analyste crédit sait expliquer ; le challenger pourra en ajouter.

Chaque variable est déclarée comme un :class:`Feature` portant sa description,
qui alimente le dictionnaire des variables du dossier de modélisation.

Fenêtres : historique complet et 12 derniers mois (``DAYS_* >= -365`` ou
``MONTHS_BALANCE >= -12``). Les tendances comparent les 12 derniers mois à
l'historique complet (une dégradation récente pèse plus qu'un incident ancien).
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

KEY = "SK_ID_CURR"
DAYS_12M = -365
MONTHS_12M = -12
MAIN_CURRENCY = "currency 1"
DPD_STATUSES = ("1", "2", "3", "4", "5")


@dataclass(frozen=True)
class Feature:
    """Variable agrégée et sa documentation.

    Attributes:
        name: nom de colonne (préfixé par la table source).
        expr: expression polars d'agrégation (évaluée dans un ``group_by``).
        description: définition métier, reprise dans le dictionnaire des variables.
        fill_zero: vrai pour les comptages ; un client absent de la table a
            alors 0 (aucun crédit), et non un manquant.
    """

    name: str
    expr: pl.Expr
    description: str
    fill_zero: bool = False


@dataclass(frozen=True)
class FeatureBlock:
    """Résultat de l'agrégation d'une source : une ligne par client."""

    source: str
    frame: pl.LazyFrame
    features: list[Feature]


def ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    """Division protégée : manquant si le dénominateur est nul, négatif ou manquant."""
    return pl.when(den > 0).then(num / den).otherwise(None)


def _aggregate(
    lf: pl.LazyFrame, source: str, features: list[Feature], order_by: list[str]
) -> FeatureBlock:
    """Agrège par client après un tri total des lignes.

    Le tri n'est pas cosmétique : une somme de flottants dépend de l'ordre
    d'addition, et ni les jointures ni les ``group_by`` polars ne garantissent cet
    ordre. Sans tri, deux exécutions diffèrent d'environ 1e-12, ce qui suffit à
    casser la reproductibilité bit à bit exigée par l'audit.
    """
    frame = (
        lf.sort(KEY, *order_by)
        .group_by(KEY, maintain_order=True)
        .agg(f.expr.alias(f.name) for f in features)
    )
    return FeatureBlock(source, frame, features)


# --- Bureau de crédit ---------------------------------------------------------


def bureau_balance_by_credit(bureau_balance: pl.LazyFrame) -> pl.LazyFrame:
    """Résume l'historique mensuel de chaque crédit déclaré (``SK_ID_BUREAU``)."""
    is_dpd = pl.col("STATUS").is_in(DPD_STATUSES)
    status_level = pl.when(is_dpd).then(pl.col("STATUS").cast(pl.Int8, strict=False)).otherwise(0)
    recent = pl.col("MONTHS_BALANCE") >= MONTHS_12M
    return (
        bureau_balance.sort("SK_ID_BUREAU", "MONTHS_BALANCE")
        .group_by("SK_ID_BUREAU", maintain_order=True)
        .agg(
            pl.len().alias("bb_n_months"),
            is_dpd.mean().alias("bb_dpd_share"),
            is_dpd.filter(recent).mean().alias("bb_dpd_share_12m"),
            status_level.max().alias("bb_worst_status"),
        )
    )


def bureau_features(bureau: pl.LazyFrame, bureau_balance: pl.LazyFrame) -> FeatureBlock:
    """Variables issues des crédits déclarés dans d'autres établissements.

    Les montants ne sont agrégés que pour la devise principale (``currency 1``,
    plus de 99,9 % des lignes) : additionner des devises différentes n'a pas de sens.
    Les crédits de ``bureau_balance`` absents de ``bureau`` sont écartés par la jointure.
    """
    lf = bureau.join(bureau_balance_by_credit(bureau_balance), on="SK_ID_BUREAU", how="left")
    active = pl.col("CREDIT_ACTIVE") == "Active"
    main_ccy = pl.col("CREDIT_CURRENCY") == MAIN_CURRENCY
    recent = pl.col("DAYS_CREDIT") >= DAYS_12M
    debt_active = pl.col("AMT_CREDIT_SUM_DEBT").filter(active & main_ccy).sum()
    credit_active = pl.col("AMT_CREDIT_SUM").filter(active & main_ccy).sum()
    features = [
        Feature("BUR_N_CREDITS", pl.len(), "Nombre de crédits déclarés au bureau", True),
        Feature("BUR_N_ACTIVE", active.sum(), "Nombre de crédits actifs au bureau", True),
        Feature("BUR_ACTIVE_SHARE", active.mean(), "Part des crédits bureau encore actifs"),
        Feature(
            "BUR_N_CREDITS_12M",
            recent.sum(),
            "Crédits ouverts dans les 12 mois précédant la demande (recherche de crédit)",
            True,
        ),
        Feature(
            "BUR_DAYS_LAST_CREDIT",
            pl.col("DAYS_CREDIT").max(),
            "Ancienneté (jours, négatif) du crédit bureau le plus récent",
        ),
        Feature(
            "BUR_DAYS_FIRST_CREDIT",
            pl.col("DAYS_CREDIT").min(),
            "Ancienneté (jours, négatif) du premier crédit bureau : profondeur d'historique",
        ),
        Feature(
            "BUR_N_BAD_DEBT",
            pl.col("CREDIT_ACTIVE").is_in(["Bad debt", "Sold"]).sum(),
            "Crédits bureau passés en perte ou cédés",
            True,
        ),
        Feature("BUR_DEBT_ACTIVE", debt_active, "Encours restant dû sur les crédits actifs"),
        Feature(
            "BUR_DEBT_RATIO_ACTIVE",
            ratio(debt_active, credit_active),
            "Encours restant / montant initial des crédits actifs (avancement du remboursement)",
        ),
        Feature(
            "BUR_OVERDUE_AMT",
            pl.col("AMT_CREDIT_SUM_OVERDUE").filter(main_ccy).sum(),
            "Montant total en retard au bureau à la date de la demande",
        ),
        Feature(
            "BUR_MAX_DAYS_OVERDUE",
            pl.col("CREDIT_DAY_OVERDUE").max(),
            "Retard maximal en jours sur un crédit bureau à la date de la demande",
        ),
        Feature(
            "BUR_N_PROLONGATIONS",
            pl.col("CNT_CREDIT_PROLONG").sum(),
            "Nombre total de prolongations de crédits bureau",
            True,
        ),
        Feature(
            "BUR_N_CREDIT_CARDS",
            (pl.col("CREDIT_TYPE") == "Credit card").sum(),
            "Nombre de cartes de crédit déclarées au bureau",
            True,
        ),
        Feature(
            "BUR_REMAINING_DAYS_MAX",
            pl.col("DAYS_CREDIT_ENDDATE").filter(active).max(),
            "Durée restante maximale (jours) des crédits actifs, date contractuelle prévue",
        ),
        Feature(
            "BUR_BB_DPD_SHARE",
            pl.col("bb_dpd_share").mean(),
            "Part moyenne des mois en retard (statut 1 à 5) sur l'historique bureau",
        ),
        Feature(
            "BUR_BB_DPD_SHARE_12M",
            pl.col("bb_dpd_share_12m").mean(),
            "Part moyenne des mois en retard sur les 12 derniers mois",
        ),
        Feature(
            "BUR_BB_WORST_STATUS",
            pl.col("bb_worst_status").max(),
            "Pire statut de retard observé au bureau (0 = jamais, 5 = 120 jours et plus ou perte)",
        ),
    ]
    return _aggregate(lf, "bureau", features, ["SK_ID_BUREAU"])


# --- Demandes antérieures chez Home Credit -------------------------------------


def previous_features(previous: pl.LazyFrame) -> FeatureBlock:
    """Variables issues des demandes antérieures (accordées, refusées, annulées)."""
    status = pl.col("NAME_CONTRACT_STATUS")
    approved = status == "Approved"
    refused = status == "Refused"
    recent = pl.col("DAYS_DECISION") >= DAYS_12M
    features = [
        Feature("PREV_N", pl.len(), "Nombre de demandes antérieures", True),
        Feature("PREV_N_APPROVED", approved.sum(), "Demandes antérieures accordées", True),
        Feature("PREV_N_REFUSED", refused.sum(), "Demandes antérieures refusées", True),
        Feature("PREV_REFUSED_SHARE", refused.mean(), "Taux de refus historique du client"),
        Feature("PREV_N_12M", recent.sum(), "Demandes déposées dans les 12 derniers mois", True),
        Feature(
            "PREV_N_REFUSED_12M",
            (refused & recent).sum(),
            "Refus dans les 12 derniers mois",
            True,
        ),
        Feature(
            "PREV_DAYS_LAST_DECISION",
            pl.col("DAYS_DECISION").max(),
            "Ancienneté (jours, négatif) de la dernière décision",
        ),
        Feature(
            "PREV_ASKED_GRANTED_RATIO",
            ratio(pl.col("AMT_APPLICATION"), pl.col("AMT_CREDIT")).filter(approved).mean(),
            "Montant demandé / accordé, moyenne des accords (< 1 = assurance ou frais financés en plus)",
        ),
        Feature(
            "PREV_AMT_CREDIT_MEAN",
            pl.col("AMT_CREDIT").filter(approved).mean(),
            "Montant moyen des crédits antérieurs accordés",
        ),
        Feature(
            "PREV_CNT_PAYMENT_MEAN",
            pl.col("CNT_PAYMENT").filter(approved).mean(),
            "Nombre moyen d'échéances des crédits antérieurs accordés",
        ),
        Feature(
            "PREV_DOWN_PAYMENT_RATE_MEAN",
            pl.col("RATE_DOWN_PAYMENT").filter(approved).mean(),
            "Taux d'apport moyen des crédits antérieurs accordés",
        ),
        Feature(
            "PREV_N_RUNNING",
            (approved & (pl.col("DAYS_LAST_DUE_1ST_VERSION") > 0)).sum(),
            "Crédits antérieurs dont l'échéance finale prévue est postérieure à la demande",
            True,
        ),
    ]
    return _aggregate(previous, "previous_application", features, ["SK_ID_PREV"])


# --- Historique de remboursement -----------------------------------------------


def installments_by_instalment(installments: pl.LazyFrame) -> pl.LazyFrame:
    """Regroupe les paiements fractionnés : une ligne par échéance.

    Une échéance peut être réglée en plusieurs versements (environ 650 k doublons
    sur la clé échéance). On somme les versements et on retient la date du dernier.
    """
    instalment_key = ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]
    return (
        installments.sort(*instalment_key, "DAYS_ENTRY_PAYMENT", "AMT_PAYMENT")
        .group_by(instalment_key, maintain_order=True)
        .agg(
            pl.col(KEY).first(),
            pl.col("DAYS_INSTALMENT").first(),
            pl.col("AMT_INSTALMENT").max(),
            pl.col("DAYS_ENTRY_PAYMENT").max(),
            pl.col("AMT_PAYMENT").sum(),
        )
        .with_columns(
            (pl.col("DAYS_ENTRY_PAYMENT") - pl.col("DAYS_INSTALMENT")).clip(0).alias("dpd"),
            ratio(pl.col("AMT_PAYMENT"), pl.col("AMT_INSTALMENT")).alias("paid_ratio"),
        )
    )


def installments_features(installments: pl.LazyFrame) -> FeatureBlock:
    """Comportement de paiement sur les échéances des crédits antérieurs."""
    lf = installments_by_instalment(installments)
    late = pl.col("dpd") > 0
    recent = pl.col("DAYS_INSTALMENT") >= DAYS_12M
    late_share = late.mean()
    late_share_12m = late.filter(recent).mean()
    features = [
        Feature("INST_N", pl.len(), "Nombre d'échéances observées", True),
        Feature("INST_LATE_SHARE", late_share, "Part des échéances payées en retard"),
        Feature("INST_LATE_SHARE_12M", late_share_12m, "Part des échéances en retard, 12 mois"),
        Feature(
            "INST_LATE_TREND",
            late_share_12m - late_share,
            "Tendance du retard : part 12 mois - part historique (> 0 = dégradation récente)",
        ),
        Feature(
            "INST_LATE30_SHARE",
            (pl.col("dpd") > 30).mean(),
            "Part des échéances payées avec plus de 30 jours de retard",
        ),
        Feature("INST_DPD_MEAN", pl.col("dpd").mean(), "Retard moyen par échéance (jours)"),
        Feature("INST_DPD_MAX", pl.col("dpd").max(), "Retard maximal sur une échéance (jours)"),
        Feature(
            "INST_DPD_MAX_12M",
            pl.col("dpd").filter(recent).max(),
            "Retard maximal sur une échéance, 12 mois",
        ),
        Feature(
            "INST_UNDERPAID_SHARE",
            (pl.col("paid_ratio") < 0.99).mean(),
            "Part des échéances payées à moins de 99 % du montant dû",
        ),
        Feature(
            "INST_PAID_RATIO_MEAN",
            pl.col("paid_ratio").mean(),
            "Montant payé / montant dû, moyenne par échéance",
        ),
    ]
    return _aggregate(
        lf,
        "installments_payments",
        features,
        ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"],
    )


def pos_cash_features(pos_cash: pl.LazyFrame) -> FeatureBlock:
    """Historique mensuel des crédits point de vente et cash."""
    late = pl.col("SK_DPD_DEF") > 0
    recent = pl.col("MONTHS_BALANCE") >= MONTHS_12M
    # Fenêtre calculée avant le group_by : polars n'accepte pas `.over()` dans une agrégation.
    lf = pos_cash.with_columns(
        (
            (pl.col("MONTHS_BALANCE") == pl.col("MONTHS_BALANCE").max().over("SK_ID_PREV"))
            & (pl.col("NAME_CONTRACT_STATUS") == "Active")
        ).alias("is_active_now")
    )
    is_active_now = pl.col("is_active_now")
    features = [
        Feature("POS_N_MONTHS", pl.len(), "Nombre de mois d'historique POS/cash", True),
        Feature("POS_N_LOANS", pl.col("SK_ID_PREV").n_unique(), "Nombre de crédits POS/cash", True),
        Feature("POS_DPD_SHARE", late.mean(), "Part des mois en retard (au-delà de la tolérance)"),
        Feature(
            "POS_DPD_SHARE_12M", late.filter(recent).mean(), "Part des mois en retard, 12 mois"
        ),
        Feature(
            "POS_DPD_MAX", pl.col("SK_DPD_DEF").max(), "Retard maximal (jours, hors tolérance)"
        ),
        Feature(
            "POS_N_ACTIVE",
            is_active_now.sum(),
            "Crédits POS/cash encore actifs au dernier mois observé",
            True,
        ),
        Feature(
            "POS_REMAINING_INSTALMENTS",
            pl.col("CNT_INSTALMENT_FUTURE").filter(is_active_now).sum(),
            "Échéances restant dues sur les crédits POS/cash actifs",
            True,
        ),
    ]
    return _aggregate(lf, "pos_cash_balance", features, ["SK_ID_PREV", "MONTHS_BALANCE"])


def credit_card_features(credit_card: pl.LazyFrame) -> FeatureBlock:
    """Usage des cartes de crédit Home Credit (environ 28 % des clients)."""
    utilisation = ratio(pl.col("AMT_BALANCE"), pl.col("AMT_CREDIT_LIMIT_ACTUAL"))
    recent = pl.col("MONTHS_BALANCE") >= MONTHS_12M
    late = pl.col("SK_DPD_DEF") > 0
    util_mean = utilisation.mean()
    util_12m = utilisation.filter(recent).mean()
    features = [
        Feature("CC_N_MONTHS", pl.len(), "Nombre de mois d'historique carte", True),
        Feature("CC_UTIL_MEAN", util_mean, "Taux d'utilisation moyen (solde / plafond)"),
        Feature("CC_UTIL_MAX", utilisation.max(), "Taux d'utilisation maximal"),
        Feature("CC_UTIL_MEAN_12M", util_12m, "Taux d'utilisation moyen, 12 mois"),
        Feature(
            "CC_UTIL_TREND",
            util_12m - util_mean,
            "Tendance d'utilisation : 12 mois - historique (> 0 = tension croissante)",
        ),
        Feature("CC_DPD_SHARE", late.mean(), "Part des mois en retard sur la carte"),
        Feature("CC_DPD_MAX", pl.col("SK_DPD_DEF").max(), "Retard maximal sur la carte (jours)"),
        Feature(
            "CC_ATM_DRAWINGS_MEAN",
            pl.col("AMT_DRAWINGS_ATM_CURRENT").mean(),
            "Retraits d'espèces mensuels moyens à crédit (signal de tension de trésorerie)",
        ),
        Feature(
            "CC_PAYMENT_MIN_RATIO",
            ratio(pl.col("AMT_PAYMENT_TOTAL_CURRENT"), pl.col("AMT_INST_MIN_REGULARITY")).mean(),
            "Paiement / minimum exigé, moyenne mensuelle (proche de 1 = paie le minimum)",
        ),
    ]
    return _aggregate(
        credit_card, "credit_card_balance", features, ["SK_ID_PREV", "MONTHS_BALANCE"]
    )


# --- Demande courante ----------------------------------------------------------

APPLICATION_FEATURES: list[tuple[str, pl.Expr, str]] = [
    (
        "APP_CREDIT_INCOME",
        ratio(pl.col("AMT_CREDIT"), pl.col("AMT_INCOME_TOTAL")),
        "Montant du crédit / revenu annuel",
    ),
    (
        "APP_ANNUITY_INCOME",
        ratio(pl.col("AMT_ANNUITY"), pl.col("AMT_INCOME_TOTAL")),
        "Taux d'effort : annuité / revenu annuel",
    ),
    (
        "APP_ANNUITY_CREDIT",
        ratio(pl.col("AMT_ANNUITY"), pl.col("AMT_CREDIT")),
        "Annuité / montant du crédit (inverse approché de la durée)",
    ),
    (
        "APP_GOODS_CREDIT",
        ratio(pl.col("AMT_GOODS_PRICE"), pl.col("AMT_CREDIT")),
        "Prix du bien / montant du crédit (< 1 = frais ou assurance financés)",
    ),
    ("APP_AGE_YEARS", -pl.col("DAYS_BIRTH") / 365.25, "Âge en années (variable sensible, D7)"),
    (
        "APP_EMPLOYED_AGE",
        ratio(pl.col("DAYS_EMPLOYED"), pl.col("DAYS_BIRTH").abs()).abs(),
        "Ancienneté dans l'emploi / âge",
    ),
    (
        "APP_INCOME_PER_PERSON",
        ratio(pl.col("AMT_INCOME_TOTAL"), pl.col("CNT_FAM_MEMBERS")),
        "Revenu par membre du foyer",
    ),
]


def application_features(application: pl.LazyFrame) -> pl.LazyFrame:
    """Ajoute les ratios métier à la demande courante (déjà nettoyée)."""
    return application.with_columns(expr.alias(name) for name, expr, _ in APPLICATION_FEATURES)
