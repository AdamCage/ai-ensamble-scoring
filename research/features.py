"""Label-free financial features for scored Home Credit loan applications."""

import numpy as np
import pandas as pd


AMOUNT_COLUMNS = ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE")
RAW_COLUMNS = (*AMOUNT_COLUMNS, "NAME_CONTRACT_TYPE", "DAYS_EMPLOYED", "CNT_FAM_MEMBERS")
LOCAL_SCORE_COLUMNS = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
LOCAL_RAW_COLUMNS = (*RAW_COLUMNS, *LOCAL_SCORE_COLUMNS)
FEATURE_GROUPS = {
    "affordability": ("annuity_to_income",),
    "leverage": ("credit_to_income",),
    "financing": ("credit_to_goods_price",),
    "employment": ("employment_tenure_years",),
    "household": ("household_member_count", "income_per_household_member"),
    "contract": ("contract_type",),
}
FEATURE_COLUMNS = tuple(name for group in FEATURE_GROUPS.values() for name in group)
EXPERT_COLUMNS = FEATURE_COLUMNS[:3]
RISK_DIRECTIONS = {
    **dict.fromkeys(EXPERT_COLUMNS, 1),
    "employment_tenure_years": -1,
    "household_member_count": 1,
    "income_per_household_member": -1,
}


def raw_view(frame):
    """Canonicalize eligible application fields, preserving row index."""
    data = frame.loc[:, list(AMOUNT_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    data = data.where(np.isfinite(data) & data.gt(0))
    data["NAME_CONTRACT_TYPE"] = frame["NAME_CONTRACT_TYPE"].map({
        "Cash loans": "cash", "Revolving loans": "revolving",
        "cash": "cash", "revolving": "revolving",
    })
    days = pd.to_numeric(frame["DAYS_EMPLOYED"], errors="coerce")
    data["DAYS_EMPLOYED"] = days.where(np.isfinite(days) & days.le(0))
    members = pd.to_numeric(frame["CNT_FAM_MEMBERS"], errors="coerce")
    data["CNT_FAM_MEMBERS"] = members.where(
        np.isfinite(members) & members.gt(0) & members.mod(1).eq(0)
    )
    return data


def local_raw_view(frame):
    """Add normalized external sources for the conditional local comparator."""
    data = raw_view(frame)
    scores = frame.loc[:, list(LOCAL_SCORE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    data[list(LOCAL_SCORE_COLUMNS)] = scores.where(scores.ge(0) & scores.le(1))
    return data


def build_features(frame):
    """Compute fixed economic features from the current application."""
    data = raw_view(frame)
    derived = pd.DataFrame({
        "annuity_to_income": data["AMT_ANNUITY"].div(data["AMT_INCOME_TOTAL"]),
        "credit_to_income": data["AMT_CREDIT"].div(data["AMT_INCOME_TOTAL"]),
        "credit_to_goods_price": data["AMT_CREDIT"].div(data["AMT_GOODS_PRICE"]),
        "employment_tenure_years": -data["DAYS_EMPLOYED"] / 365.25,
        "household_member_count": data["CNT_FAM_MEMBERS"],
        "income_per_household_member": data["AMT_INCOME_TOTAL"].div(data["CNT_FAM_MEMBERS"]),
    }, index=frame.index)
    derived = derived.where(np.isfinite(derived))
    derived["contract_type"] = data["NAME_CONTRACT_TYPE"]
    return derived


def expert_score(features):
    """Average bounded ratios on a fixed scale with neutral missing components."""
    ratios = features.loc[:, list(EXPERT_COLUMNS)]
    return (1 - 1 / (1 + ratios)).fillna(0.5).mean(axis=1).rename("expert_score")
